import argparse
import os
import sys
import json
import time
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_MODEL_JSON, VECTORSTORE_DIR
from src.retrieval.retriever import MedicalHybridRetriever

# Ánh xạ 6 phác đồ 2014–2017 cũ sang bản 2020–2026 mới thay thế trong kho Tier-3 PDF sạch
SUPERSEDED_FILE_MAP: Dict[str, str] = {
    "Hướng-dẫn-chẩn-đoán-và-điều-trị-Ebola.pdf": "1505_QD-BYT_Ebola_2026.pdf",
    "3319_QD-BYT_HD-chan-doan-dieu-tri-DTD-tip-2-2017.pdf": "quyet-dinh-5481-qd-byt-huong-dan-chan-doan-va-dieu-tri-dai-thao-duong-tip-2_11120219.pdf",
    "Hướng-dẫn-chẩn-đoán-và-điều-trị-bệnh-viêm-gan-vi-rút-B.pdf": "BYT__QD_ban_hanh_HDCDT_viem_gan_vi_rut_B_-_final_2_signed_8c1b5.pdf",
    "QD-1762-Ban-hành-Hướng-dẫn-chẩn-đoán-và-điều-trị-suy-tim-mạn-tính.pdf": "1857_Huong_dan_suy_tim_signed_8e519ed3f9.pdf",
    "HD_Chan_doan_dieu_tri_Di_ung_Mien_dich_2014.pdf": "HD_Di_ung_Mien_dich_lam_sang_2026.pdf",
    "Huong-dan-chan-doan-dieu-tri-du-phong-benh-lao-ban-hành-kèm-Q-.pdf": "162_QD-BYT_Benh_Lao_2024.pdf",
}
_SUPERSEDED_FILE_MAP_LOWER: Dict[str, str] = {
    k.lower(): v.lower() for k, v in SUPERSEDED_FILE_MAP.items()
}


def _is_tier3_pdf_case(case: Dict[str, Any]) -> bool:
    """Trả về True nếu ca benchmark thuộc kho phác đồ Tier-3 PDF (loại trừ ca Policy Tier-5 như MED-014)."""
    src_docs = case.get("source_document_ids", [])
    return any(str(s).lower().endswith(".pdf") for s in src_docs)


def bootstrap_ci_95(values: List[float], n_resamples: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """Tính khoảng tin cậy 95% (Bootstrap 95% CI theo chuẩn VietMed-MCQ, arXiv:2601.03792)."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return (round(lo, 4), round(hi, 4))


def _expand_expected_docs(source_document_ids: List[str]) -> List[str]:
    expanded = []
    for s in source_document_ids:
        s_low = s.lower()
        expanded.append(s_low)
        if s_low in _SUPERSEDED_FILE_MAP_LOWER:
            expanded.append(_SUPERSEDED_FILE_MAP_LOWER[s_low])
    return expanded


def _is_strict_chunk_hit(hit: Dict[str, Any], case: Dict[str, Any]) -> bool:
    """
    Chấm Retrieval CHẶT (loại bỏ lỗ hổng false-positive >=2 từ ngắn):
      - Khớp theo verbatim_supporting_quote (chuỗi con >= 25 ký tự chuẩn hóa), HOẶC
      - Khớp đúng tài liệu nguồn (source_document_ids, gồm cả bản 2020–2026 thay thế qua SUPERSEDED_FILE_MAP)
        VÀ khớp >= 55% từ khóa đặc trưng (>= 4 ký tự hoặc chứa chữ số) của ít nhất nửa số required_answer_elements.
    """
    txt_low = " ".join((hit.get("content") or "").lower().split())
    hit_fn = (hit.get("filename") or "").lower()
    src_docs = _expand_expected_docs(case.get("source_document_ids", []))
    same_doc = (not src_docs) or any(sd in hit_fn or hit_fn in sd for sd in src_docs if hit_fn)

    quotes = [
        " ".join((p.get("verbatim_supporting_quote") or "").lower().split())[:45]
        for p in case.get("ground_truth_passages", [])
    ]
    if any(len(qt) >= 25 and qt in txt_low for qt in quotes):
        return True

    if not same_doc:
        return False

    req_elems = case.get("required_answer_elements", [])
    matched_elems = 0
    for el in req_elems:
        tokens = [w.strip(".,:;()[]") for w in el.lower().split()]
        key_tokens = [w for w in tokens if len(w) >= 4 or any(ch.isdigit() for ch in w)]
        if not key_tokens:
            continue
        hit_ratio = sum(1 for w in key_tokens if w in txt_low) / len(key_tokens)
        if hit_ratio >= 0.55:
            matched_elems += 1

    return matched_elems >= max(1, (len(req_elems) + 1) // 2)


def _summarize_metrics(
    r1_list: List[float],
    r3_list: List[float],
    r5_list: List[float],
    mrr_list: List[float],
    missed_cases: List[str],
) -> Dict[str, Any]:
    n = max(1, len(r1_list))
    r1_ci = bootstrap_ci_95(r1_list)
    r3_ci = bootstrap_ci_95(r3_list)
    r5_ci = bootstrap_ci_95(r5_list)
    mrr_ci = bootstrap_ci_95(mrr_list)
    return {
        "total_cases": len(r1_list),
        "Recall@1": round(sum(r1_list) / n * 100, 1),
        "Recall@1_CI95": [round(r1_ci[0] * 100, 1), round(r1_ci[1] * 100, 1)],
        "Recall@3": round(sum(r3_list) / n * 100, 1),
        "Recall@3_CI95": [round(r3_ci[0] * 100, 1), round(r3_ci[1] * 100, 1)],
        "Recall@5": round(sum(r5_list) / n * 100, 1),
        "Recall@5_CI95": [round(r5_ci[0] * 100, 1), round(r5_ci[1] * 100, 1)],
        "MRR@5": round(sum(mrr_list) / n, 4),
        "MRR@5_CI95": list(mrr_ci),
        "missed_case_ids": missed_cases,
    }


def evaluate_retrieval_on_benchmark(
    model_key: str = "bge_m3_finetuned",
    use_cross_encoder: bool = False,
    top_k: int = 5,
    dense_weight: Optional[float] = None,
    bm25_weight: Optional[float] = None,
    candidate_pool: Optional[int] = None,
    rerank_top_n: Optional[int] = None,
    enable_rerank: bool = True,
) -> Dict[str, Any]:
    """
    Đánh giá chất lượng Retrieval chặt (Recall@1, Recall@3, Recall@5, MRR@5 + Bootstrap 95% CI)
    trên bộ `data/benchmark/model.json`, gồm cả tổng 20 ca và tập Tier-3 PDF (loại trừ ca Policy Tier-5).
    """
    with open(BENCHMARK_MODEL_JSON, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    store_dir = VECTORSTORE_DIR / model_key
    retriever = MedicalHybridRetriever(
        model_key=model_key,
        embedding_dir=str(store_dir),
        load_reranker_on_init=use_cross_encoder,
    )

    r1_list, r3_list, r5_list, mrr_list = [], [], [], []
    pdf_r1, pdf_r3, pdf_r5, pdf_mrr = [], [], [], []
    latencies = []
    missed_cases = []
    pdf_missed_cases = []
    excluded_non_pdf_cases = []

    search_kwargs: Dict[str, Any] = {
        "top_k": top_k,
        "enable_rerank": enable_rerank,
        "use_cross_encoder": use_cross_encoder,
        "only_patient_safe": False,
    }
    if dense_weight is not None:
        search_kwargs["dense_weight"] = dense_weight
    if bm25_weight is not None:
        search_kwargs["bm25_weight"] = bm25_weight
    if candidate_pool is not None:
        search_kwargs["candidate_pool"] = candidate_pool
    if rerank_top_n is not None:
        search_kwargs["rerank_top_n"] = rerank_top_n

    for c in cases:
        q = c["query"]
        t0 = time.perf_counter()
        hits = retriever.search_hybrid(query=q, **search_kwargs)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        matched_rank = None
        for idx, h in enumerate(hits, 1):
            if _is_strict_chunk_hit(h, c):
                matched_rank = idx
                break

        v1 = 1.0 if (matched_rank is not None and matched_rank <= 1) else 0.0
        v3 = 1.0 if (matched_rank is not None and matched_rank <= 3) else 0.0
        v5 = 1.0 if (matched_rank is not None and matched_rank <= 5) else 0.0
        vmrr = (1.0 / matched_rank) if matched_rank is not None else 0.0

        r1_list.append(v1)
        r3_list.append(v3)
        r5_list.append(v5)
        mrr_list.append(vmrr)
        if matched_rank is None:
            missed_cases.append(c["case_id"])

        if _is_tier3_pdf_case(c):
            pdf_r1.append(v1)
            pdf_r3.append(v3)
            pdf_r5.append(v5)
            pdf_mrr.append(vmrr)
            if matched_rank is None:
                pdf_missed_cases.append(c["case_id"])
        else:
            excluded_non_pdf_cases.append(c["case_id"])

    all_summary = _summarize_metrics(r1_list, r3_list, r5_list, mrr_list, missed_cases)
    pdf_summary = _summarize_metrics(pdf_r1, pdf_r3, pdf_r5, pdf_mrr, pdf_missed_cases)
    pdf_summary["excluded_non_pdf_case_ids"] = excluded_non_pdf_cases

    return {
        "model_key": model_key,
        "use_cross_encoder": use_cross_encoder,
        "enable_rerank": enable_rerank,
        "scoring_mode": "strict_doc_with_superseded_map_and_quote_or_55pct_element_tokens",
        **all_summary,
        "tier3_pdf_only": pdf_summary,
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HealthTriage-VN Retrieval on model.json")
    parser.add_argument("--model-key", default="bge_m3_finetuned")
    parser.add_argument("--use-cross-encoder", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--dense-weight", type=float, default=None)
    parser.add_argument("--bm25-weight", type=float, default=None)
    parser.add_argument("--candidate-pool", type=int, default=None)
    parser.add_argument("--rerank-top-n", type=int, default=None)
    args = parser.parse_args()

    res = evaluate_retrieval_on_benchmark(
        model_key=args.model_key,
        use_cross_encoder=args.use_cross_encoder,
        enable_rerank=not args.no_rerank,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
        candidate_pool=args.candidate_pool,
        rerank_top_n=args.rerank_top_n,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
