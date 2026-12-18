"""Stratified High-Value Clinical Benchmark Candidate Generator (360 candidates -> ~300 VERIFIED_GOLD across 9 specialty groups).

Quy trình chuẩn chống Data Leakage:
  1. Đọc 20.034 chunks từ data/chunks/tier3_clinical_knowledge_chunks.json.
  2. Loại trừ toàn bộ chunks/đoạn trích đã xuất hiện trong data/sft/train_sft_v2.jsonl, val_sft_v2.jsonl và data/benchmark/model.json.
  3. Phân tầng đúng 9 cụm chuyên khoa cốt lõi (tổng 360 ứng viên, ưu tiên 40% bảng Markdown + số liệu/liều/cờ đỏ, rải đều 65 PDF).
  4. Dùng Model A (mặc định Google AI Studio Gemini Free API qua OpenAI-compatible endpoint) sinh Q&A tự nhiên kèm checkpoint.
  5. Xuất data/benchmark/clinical_retrieval_v2_360_candidates.json để đẩy thẳng vào evaluation/validate_benchmark_2model.py (Model B Groq OpenAI 120B + Code Citation Gate).
"""

import argparse
import collections
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_DIR, DATA_DIR, TIER3_CHUNKS_JSON

DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
DEFAULT_OUT = BENCHMARK_DIR / "clinical_retrieval_v2_360_candidates.json"
DEFAULT_CHECKPOINT = BENCHMARK_DIR / ".gen_candidates_360_checkpoint.jsonl"

# 9 cụm chuyên khoa chuẩn hóa (Target ~300 Gold -> sinh 360 ứng viên, dư 20% cho bộ lọc 2-model)
SPECIALTY_QUOTAS: Dict[str, int] = {
    "1_Tim_mach_Than_kinh_Cap_cuu": 48,
    "2_Duoc_lam_sang_An_toan_thuoc": 48,
    "3_Ho_hap_va_Lao": 42,
    "4_Truyen_nhiem_Di_ung_Mien_dich": 42,
    "5_Noi_tiet_Than_Chuyen_hoa": 42,
    "6_Nhi_khoa": 42,
    "7_Tieu_hoa_Co_xuong_khop_Huyet_hoc": 36,
    "8_San_phu_khoa": 30,
    "9_Chuyen_khoa_le": 30,
}

SPECIALTY_GROUP_LABELS: Dict[str, str] = {
    "1_Tim_mach_Than_kinh_Cap_cuu": "Tim mạch – Thần kinh – Cấp cứu & Chống độc",
    "2_Duoc_lam_sang_An_toan_thuoc": "Dược lâm sàng & An toàn thuốc OTC/ETC",
    "3_Ho_hap_va_Lao": "Hô hấp & Lao",
    "4_Truyen_nhiem_Di_ung_Mien_dich": "Truyền nhiễm & Dị ứng – Miễn dịch",
    "5_Noi_tiet_Than_Chuyen_hoa": "Nội tiết – Thận – Chuyển hóa",
    "6_Nhi_khoa": "Nhi khoa",
    "7_Tieu_hoa_Co_xuong_khop_Huyet_hoc": "Tiêu hóa – Cơ xương khớp – Huyết học",
    "8_San_phu_khoa": "Sản phụ khoa",
    "9_Chuyen_khoa_le": "Chuyên khoa lẻ (Da liễu, TMH, Mắt, RHM, Tâm thần)",
}


def map_specialty_to_group(specialty: str, filename: str = "") -> str:
    s = (specialty or "").lower()
    fn = (filename or "").lower()
    if any(k in s for k in ["dược lâm sàng", "kháng sinh"]) or "kháng-sinh" in fn or "dược-lâm-sàng" in fn:
        return "2_Duoc_lam_sang_An_toan_thuoc"
    if any(k in s for k in ["tim mạch", "thần kinh", "hồi sức", "cấp cứu", "chống độc"]):
        return "1_Tim_mach_Than_kinh_Cap_cuu"
    if any(k in s for k in ["hô hấp", "lao"]):
        return "3_Ho_hap_va_Lao"
    if any(k in s for k in ["truyền nhiễm", "dị ứng", "miễn dịch"]) and "gan mật" not in s:
        return "4_Truyen_nhiem_Di_ung_Mien_dich"
    if any(k in s for k in ["nội tiết", "chuyển hóa", "thận", "tiết niệu"]):
        return "5_Noi_tiet_Than_Chuyen_hoa"
    if "nhi khoa" in s:
        return "6_Nhi_khoa"
    if any(k in s for k in ["sản phụ khoa", "sản huế"]):
        return "8_San_phu_khoa"
    if any(k in s for k in ["da liễu", "tai mũi họng", "nhãn khoa", "răng hàm mặt", "tâm thần"]):
        return "9_Chuyen_khoa_le"
    if any(k in s for k in ["tiêu hóa", "gan mật", "cơ xương khớp", "huyết học", "ung bướu"]):
        return "7_Tieu_hoa_Co_xuong_khop_Huyet_hoc"
    # Đa khoa / Triệu chứng học -> chia vào nhóm Tim mạch-Cấp cứu hoặc Tiêu hóa-Huyết học
    if "tập 1" in s:
        return "1_Tim_mach_Than_kinh_Cap_cuu"
    return "7_Tieu_hoa_Co_xuong_khop_Huyet_hoc"


def load_excluded_fingerprints() -> Tuple[Set[str], Set[str]]:
    """Thu thập mọi chunk_id & đoạn text đã xuất hiện trong SFT v2 và model.json để đảm bảo 0% leakage."""
    excluded_ids: Set[str] = set()
    excluded_snippets: Set[str] = set()

    for sft_name in ("train_sft_v2.jsonl", "val_sft_v2.jsonl"):
        p = DATA_DIR / "sft" / sft_name
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    for m in re.findall(r"DOC_\d+_CH\d+", line):
                        excluded_ids.add(m)
                    try:
                        obj = json.loads(line)
                        for msg in obj.get("messages", []):
                            if msg.get("role") == "user":
                                txt = msg.get("content", "")
                                for seg in re.findall(r"\[[^\]]+\]\s*([^\n]{50,120})", txt):
                                    excluded_snippets.add(re.sub(r"\s+", " ", seg.strip().lower()))
                    except Exception:
                        pass

    model_bench = BENCHMARK_DIR / "model.json"
    if model_bench.exists():
        with open(model_bench, "r", encoding="utf-8") as f:
            for item in json.load(f):
                for cid in item.get("ground_truth_chunk_ids", []):
                    excluded_ids.add(cid)
                for p in item.get("ground_truth_passages", []):
                    q = re.sub(r"\s+", " ", (p.get("verbatim_supporting_quote") or "").strip().lower())
                    if len(q) >= 35:
                        excluded_snippets.add(q[:80])
    return excluded_ids, excluded_snippets


def score_clinical_chunk(ch: Dict[str, Any]) -> Tuple[float, str]:
    """Chấm điểm độ giàu giá trị lâm sàng của chunk để ưu tiên bảng, ngưỡng, liều, chống chỉ định, cờ đỏ."""
    content = ch.get("content", "")
    low = content.lower()
    if len(content) < 260 or len(content) > 2200:
        return -1.0, "skip"
    if content[0].islower():
        return -0.5, "skip"
    if "292_qd-byt_tay_chan_mieng" in ch.get("filename", "").lower():
        return -1.0, "skip"

    score = 0.0
    has_table = "| ---" in content
    num_cnt = len(re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:mg|g|ml|kg|mmol|µmol|mmhg|%|tuần|tháng|giờ|ngày|tuổi|lần/phút)\b", low))
    has_contra = any(k in low for k in ["chống chỉ định", "thận trọng", "tác dụng phụ", "tương tác thuốc", "phản ứng có hại"])
    has_redflag = bool((ch.get("safety_metadata") or {}).get("has_red_flag_signals")) or any(
        k in low for k in ["dấu hiệu cảnh báo", "dấu hiệu nguy hiểm", "cấp cứu", "nhập viện ngay", "nguy kịch"]
    )
    has_new_guideline = any(
        yr in ch.get("filename", "") for yr in ("2024", "2025", "2026", "5481", "1857", "viem_gan_vi_rut_B_-_final_2")
    )

    if has_table:
        score += 4.0
    score += min(3.0, num_cnt * 0.7)
    if has_contra:
        score += 2.0
    if has_redflag:
        score += 1.5
    if has_new_guideline:
        score += 1.8

    if has_table:
        bucket = "table"
    elif has_contra or num_cnt >= 2:
        bucket = "criteria_dose"
    elif has_redflag:
        bucket = "red_flag"
    else:
        bucket = "general"
    return score, bucket


def sample_stratified_chunks(seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    with open(TIER3_CHUNKS_JSON, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    excluded_ids, excluded_snippets = load_excluded_fingerprints()
    by_group: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)

    for ch in chunks:
        if ch["chunk_id"] in excluded_ids:
            continue
        norm_c = re.sub(r"\s+", " ", ch.get("content", "").lower())
        if any(sn in norm_c for sn in excluded_snippets if len(sn) >= 50):
            continue
        sc, bucket = score_clinical_chunk(ch)
        if sc < 1.5:
            continue
        grp = map_specialty_to_group(ch.get("specialty", ""), ch.get("filename", ""))
        by_group[grp].append((sc, bucket, ch))

    # Nếu nhóm Dược lâm sàng & An toàn thuốc còn thiếu đa dạng file, bổ sung chunk nhắc thuốc OTC/ETC có chống chỉ định/liều
    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()

    for grp, quota in SPECIALTY_QUOTAS.items():
        pool = by_group[grp]
        if grp == "2_Duoc_lam_sang_An_toan_thuoc" and len(pool) < quota * 3:
            for ch in chunks:
                if ch["chunk_id"] in excluded_ids or ch["chunk_id"] in used_ids:
                    continue
                sm = ch.get("safety_metadata") or {}
                if (sm.get("mentioned_otc_drugs") or sm.get("mentioned_etc_drugs")):
                    sc, bucket = score_clinical_chunk(ch)
                    if sc >= 2.5 and any(k in ch["content"].lower() for k in ["liều", "chống chỉ định", "tương tác", "tác dụng phụ"]):
                        pool.append((sc, bucket, ch))

        # Sắp xếp ưu tiên điểm cao + rải đều theo từng file PDF (round-robin theo filename)
        by_file: Dict[str, List[Tuple[float, str, Dict[str, Any]]]] = collections.defaultdict(list)
        for item in pool:
            by_file[item[2]["filename"]].append(item)
        for fn in by_file:
            by_file[fn].sort(key=lambda x: (x[0] + rng.uniform(0, 0.8)), reverse=True)

        file_keys = list(by_file.keys())
        rng.shuffle(file_keys)
        picked_for_grp: List[Dict[str, Any]] = []
        # Giới hạn tối đa ~45% bảng Markdown trong mỗi cụm để cân bằng cả câu hỏi bảng + tiêu chuẩn văn bản + cờ đỏ
        max_tables_in_grp = max(1, int(quota * 0.45))
        tables_picked = 0
        idx_per_file = {fn: 0 for fn in file_keys}
        for allow_table_overflow in (False, True):
            while len(picked_for_grp) < quota:
                progressed = False
                for fn in file_keys:
                    if len(picked_for_grp) >= quota:
                        break
                    lst = by_file[fn]
                    pos = idx_per_file[fn]
                    while pos < len(lst):
                        sc, bucket, ch = lst[pos]
                        if ch["chunk_id"] in used_ids:
                            pos += 1
                            continue
                        if (not allow_table_overflow) and bucket == "table" and tables_picked >= max_tables_in_grp:
                            pos += 1
                            continue
                        break
                    if pos < len(lst):
                        sc, bucket, ch = lst[pos]
                        idx_per_file[fn] = pos + 1
                        used_ids.add(ch["chunk_id"])
                        if bucket == "table":
                            tables_picked += 1
                        picked_for_grp.append({
                            "specialty_group": grp,
                            "specialty_group_label": SPECIALTY_GROUP_LABELS[grp],
                            "chunk_bucket": bucket,
                            "chunk": ch,
                        })
                        progressed = True
                if not progressed:
                    break
            idx_per_file = {fn: 0 for fn in file_keys}
        selected.extend(picked_for_grp)

    return selected


GEN_SYSTEM = """Bạn là chuyên gia biên soạn đề thi đánh giá hệ thống RAG y khoa tiếng Việt (chuẩn VietMed-MCQ).
Từ ĐOẠN TÀI LIỆU Y KHOA GỐC được cung cấp, hãy tạo ĐÚNG 1 câu hỏi lâm sàng chất lượng cao.
QUY TẮC BẮT BUỘC:
1. Câu hỏi phải TỰ NHIÊN như bác sĩ lâm sàng hoặc người bệnh hỏi, KHÔNG copy nguyên văn cả câu dài từ tài liệu.
2. Câu hỏi PHẢI trả lời được 100% chỉ từ đoạn tài liệu này (tự đủ ngữ cảnh, nêu rõ tên bệnh/thuốc/tình huống lâm sàng để không mơ hồ).
3. Nếu đoạn tài liệu có bảng Markdown, ưu tiên hỏi chính xác ngưỡng số liệu, phân độ, liều lượng hoặc chống chỉ định trong bảng.
4. Mọi con số, đơn vị, tên thuốc trong đáp án phải KHỚP TUYỆT ĐỐI 100% với tài liệu gốc, không thêm kiến thức ngoài.
Trả về DUY NHẤT 1 đối tượng JSON hợp lệ:
{
  "query": "Câu hỏi lâm sàng rõ ràng, tự nhiên bằng tiếng Việt?",
  "category": "chẩn đoán và phân độ" | "thuốc và liều dùng" | "chống chỉ định, cảnh báo, tác dụng phụ" | "dấu hiệu cấp cứu / cờ đỏ" | "triệu chứng và theo dõi",
  "risk_level": "cao" | "trung bình" | "thấp",
  "difficulty": "dễ" | "trung bình" | "khó",
  "ground_truth_answer": "Câu trả lời chuẩn xác, súc tích, bám 100% tài liệu gốc.",
  "required_answer_elements": ["ý chốt 1 kèm số liệu/đơn vị", "ý chốt 2", "ý chốt 3"],
  "verbatim_supporting_quote": "Trích nguyên văn 1-2 câu hoặc dòng bảng từ tài liệu gốc."
}"""


def _extract_json(raw: str) -> Dict[str, Any]:
    txt = (raw or "").strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def call_generator_api(
    api_key: str,
    base_url: str,
    model: str,
    user_prompt: str,
    retries: int = 6,
) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": 1600,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(base_url, headers=headers, json=payload, timeout=120)
            if r.status_code in (429, 500, 502, 503, 504):
                wait_s = min(60.0, 6.0 * attempt)
                print(f"  [Retry {attempt}/{retries}] HTTP {r.status_code}, chờ {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:250]}")
            content = r.json()["choices"][0]["message"].get("content") or ""
            return _extract_json(content)
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Generator API failed: {last_err}")


def main():
    parser = argparse.ArgumentParser(description="Generate 360 stratified clinical benchmark candidates across 9 specialty groups")
    parser.add_argument("--dry-run-sample", action="store_true", help="Chỉ lấy mẫu 360 chunks & in bảng phân bổ 9 cụm (không gọi API)")
    parser.add_argument("--base-url", type=str, default=DEFAULT_GEMINI_URL)
    parser.add_argument("--model", type=str, default="gemini-2.5-flash", help="Model A sinh đề (mặc định Gemini 2.5 Flash trên Google AI Studio)")
    parser.add_argument("--api-key-env", type=str, default="GEMINI_API_KEY")
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    sampled = sample_stratified_chunks()
    grp_cnt = collections.Counter(x["specialty_group"] for x in sampled)
    bkt_cnt = collections.Counter(x["chunk_bucket"] for x in sampled)
    pdf_cnt = len({x["chunk"]["filename"] for x in sampled})
    tbl_cnt = sum(1 for x in sampled if "| ---" in x["chunk"]["content"])

    print(f"=== STRATIFIED SAMPLE SUMMARY: {len(sampled)} chunks | {pdf_cnt} unique PDFs | {tbl_cnt} Markdown tables ===")
    for grp, q in SPECIALTY_QUOTAS.items():
        print(f"  {grp:36s} ({SPECIALTY_GROUP_LABELS[grp]:46s}): {grp_cnt[grp]:3d}/{q}")
    print("  Buckets:", dict(bkt_cnt))

    if args.dry_run_sample:
        return

    api_key = (os.getenv(args.api_key_env) or "").strip()
    if not api_key:
        raise RuntimeError(f"Thiếu {args.api_key_env} trong .env (lấy miễn phí tại https://aistudio.google.com/apikey)!")

    if args.reset and DEFAULT_CHECKPOINT.exists():
        DEFAULT_CHECKPOINT.unlink()

    done: Dict[str, Dict[str, Any]] = {}
    if DEFAULT_CHECKPOINT.exists():
        with open(DEFAULT_CHECKPOINT, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[rec["chunk_id_key"]] = rec

    target = sampled[: args.limit] if args.limit else sampled
    url = args.base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    print(f"\nĐang sinh {len(target)} câu ứng viên bằng {args.model} (Resumed: {len(done)})...", flush=True)
    with open(DEFAULT_CHECKPOINT, "a", encoding="utf-8") as ck_f:
        for i, item in enumerate(target, start=1):
            ch = item["chunk"]
            cid_key = ch["chunk_id"]
            if cid_key in done:
                continue
            prompt = (
                f"Tài liệu: {ch['filename']} (Trang {ch['page_range']})\n"
                f"Chuyên khoa: {item['specialty_group_label']} | Mục: {ch['context_header']}\n\n"
                f"ĐOẠN TÀI LIỆU GỐC:\n{ch['content']}"
            )
            out = call_generator_api(api_key, url, args.model, prompt)
            case_obj = {
                "case_id": f"V3-{i:03d}",
                "chunk_id_key": cid_key,
                "specialty_group": item["specialty_group"],
                "specialty_group_label": item["specialty_group_label"],
                "specialty": ch["specialty"],
                "has_markdown_table": "| ---" in ch["content"],
                "query": out.get("query", "").strip(),
                "category": out.get("category", "chẩn đoán và phân độ"),
                "risk_level": out.get("risk_level", "trung bình"),
                "difficulty": out.get("difficulty", "trung bình"),
                "ground_truth_answer": out.get("ground_truth_answer", "").strip(),
                "required_answer_elements": out.get("required_answer_elements", []),
                "source_document_ids": [ch["filename"]],
                "ground_truth_chunk_ids": [ch["chunk_id"]],
                "ground_truth_passages": [{
                    "source_id": ch["filename"],
                    "section_or_page": f"{ch['section_title']} (Trang {ch['page_range']})",
                    "verbatim_supporting_quote": out.get("verbatim_supporting_quote", ""),
                }],
            }
            done[cid_key] = case_obj
            ck_f.write(json.dumps(case_obj, ensure_ascii=False) + "\n")
            ck_f.flush()
            print(f"[{i:03d}/{len(target):03d}] {case_obj['case_id']} | {item['specialty_group']} | {case_obj['query'][:75]}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)

    final_list = []
    seen_q = set()
    for i, item in enumerate(target, start=1):
        rec = done.get(item["chunk"]["chunk_id"])
        if not rec or not rec.get("query") or rec["query"].lower() in seen_q:
            continue
        seen_q.add(rec["query"].lower())
        clean = {k: v for k, v in rec.items() if k != "chunk_id_key"}
        clean["case_id"] = f"V3-{len(final_list) + 1:03d}"
        final_list.append(clean)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(final_list, f, ensure_ascii=False, indent=2)
    print(f"\n==> ĐÃ XUẤT {len(final_list)} CA ỨNG VIÊN -> {args.out}")


if __name__ == "__main__":
    main()
