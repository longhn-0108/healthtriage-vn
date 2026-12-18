"""Rebuild Tier 1 (DAV OTC - remove revoked SĐK) & Tier 3 (65 clean MOH PDFs with Markdown tables + overlap + dedup)."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DOCS_PDF_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TIER1_DAV_OTC_JSON,
    TIER2_FORMULARY_JSON,
    TIER3_CATALOG_CSV,
    TIER3_CHUNKS_JSON,
)
from src.ingestion.loader import classify_document_metadata
from src.ingestion.chunker import process_pdf_document


def clean_tier1_dav_otc() -> Dict[str, int]:
    """Lọc bỏ các thuốc đã rút số đăng ký (is_da_rut_sdk=True) khỏi DAV OTC Registry."""
    dav_json = Path(TIER1_DAV_OTC_JSON)
    dav_csv = RAW_DATA_DIR / "dav_otc" / "dav_otc_registry.csv"
    stats = {"before": 0, "removed_revoked": 0, "after": 0}

    if dav_json.exists():
        with open(dav_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, list):
            stats["before"] = len(records)
            kept = [r for r in records if not bool(r.get("is_da_rut_sdk", False))]
            stats["removed_revoked"] = stats["before"] - len(kept)
            stats["after"] = len(kept)
            if stats["removed_revoked"] > 0:
                with open(dav_json, "w", encoding="utf-8") as f:
                    json.dump(kept, f, ensure_ascii=False, indent=2)

    if dav_csv.exists():
        with open(dav_csv, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        kept_rows = [
            r for r in rows
            if str(r.get("is_da_rut_sdk", "")).strip().lower() not in ("true", "1", "yes")
        ]
        if len(kept_rows) != len(rows) and fieldnames:
            with open(dav_csv, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(kept_rows)

    return stats


def _build_drug_patterns():
    otc_names: Set[str] = set()
    etc_names: Set[str] = set()
    if Path(TIER2_FORMULARY_JSON).exists():
        with open(TIER2_FORMULARY_JSON, "r", encoding="utf-8") as f:
            drugs = json.load(f)
        for d in drugs:
            name = (d.get("drug_name") or "").strip().lower()
            if len(name) < 4:
                continue
            status = (d.get("otc_status") or "").upper()
            if "OTC" in status and "ETC" not in status:
                otc_names.add(name)
            else:
                etc_names.add(name)
    otc_pat = (
        re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(otc_names, key=len, reverse=True)) + r")\b", re.I)
        if otc_names
        else None
    )
    etc_pat = (
        re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(etc_names, key=len, reverse=True)) + r")\b", re.I)
        if etc_names
        else None
    )
    return otc_pat, etc_pat


def _process_one_pdf(args: Tuple[int, str, str]) -> Tuple[int, List[Dict], Dict]:
    idx, fn, docs_dir = args
    otc_pat, etc_pat = _build_drug_patterns()
    meta = classify_document_metadata(fn)
    chunks, stat = process_pdf_document(
        docs_dir=docs_dir,
        meta=meta,
        doc_index=idx,
        otc_pattern=otc_pat,
        etc_pattern=etc_pat,
    )
    return idx, chunks, stat


def rebuild_tier3_chunks() -> Dict[str, object]:
    """Re-chunk toàn bộ PDF sạch trong data/raw/clinical_pdfs/ với Markdown tables + overlap + dedup."""
    pdf_files = sorted(
        f for f in os.listdir(DOCS_PDF_DIR)
        if f.lower().endswith(".pdf") and os.path.isfile(os.path.join(DOCS_PDF_DIR, f))
    )

    tasks = [(idx, fn, str(DOCS_PDF_DIR)) for idx, fn in enumerate(pdf_files, start=1)]
    results_by_idx: Dict[int, Tuple[List[Dict], Dict]] = {}
    max_workers = min(6, max(1, (os.cpu_count() or 4) - 1))
    print(f"Processing {len(pdf_files)} PDFs using {max_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_process_one_pdf, t): t[1] for t in tasks}
        done_cnt = 0
        for fut in as_completed(futures):
            idx, chunks, stat = fut.result()
            results_by_idx[idx] = (chunks, stat)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(pdf_files):
                print(f"  [{done_cnt}/{len(pdf_files)}] done: {stat['filename']} ({len(chunks)} chunks)", flush=True)

    all_chunks: List[Dict] = []
    doc_stats: List[Dict] = []
    global_hashes: Set[str] = set()
    global_dups_removed = 0

    for idx in range(1, len(pdf_files) + 1):
        chunks, stat = results_by_idx[idx]
        kept_doc_chunks = []
        for ch in chunks:
            h = hashlib.md5(re.sub(r"\s+", " ", ch["content"].lower()).encode("utf-8")).hexdigest()
            if h in global_hashes:
                global_dups_removed += 1
                continue
            global_hashes.add(h)
            kept_doc_chunks.append(ch)
        stat["total_chunks"] = len(kept_doc_chunks)
        all_chunks.extend(kept_doc_chunks)
        doc_stats.append(stat)

    with open(TIER3_CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False)

    table_chunks = sum(1 for c in all_chunks if "| ---" in c["content"])
    restricted_chunks = sum(1 for c in all_chunks if c["safety_metadata"]["prescription_regimen_restricted"])
    short_chunks = sum(1 for c in all_chunks if len(c["content"]) < 100)
    lowercase_starts = sum(1 for c in all_chunks if c["content"] and c["content"][0].islower())

    summary = {
        "total_pdfs_processed": len(pdf_files),
        "total_chunks": len(all_chunks),
        "table_markdown_chunks": table_chunks,
        "restricted_inpatient_chunks": restricted_chunks,
        "patient_safe_chunks": len(all_chunks) - restricted_chunks,
        "global_duplicates_removed": global_dups_removed,
        "short_chunks_under_100": short_chunks,
        "lowercase_start_chunks": lowercase_starts,
        "lowercase_start_ratio": round(lowercase_starts / max(len(all_chunks), 1), 4),
        "docs": doc_stats,
    }
    stats_path = PROCESSED_DATA_DIR / "tier3_build_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    print("=== 1. Cleaning Tier 1 DAV OTC (removing revoked SĐK) ===")
    dav_res = clean_tier1_dav_otc()
    print(json.dumps(dav_res, ensure_ascii=False))

    print("\n=== 2. Rebuilding Tier 3 Clinical Chunks (65 clean PDFs + Tables + Overlap + Dedup) ===")
    t3_res = rebuild_tier3_chunks()
    printable = {k: v for k, v in t3_res.items() if k != "docs"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
