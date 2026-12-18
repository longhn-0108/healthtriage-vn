import re
import sys
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_MODEL_JSON
from src.pipeline import HealthTriageRAGPipeline, verify_numeric_grounding


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a_v = np.asarray(a, dtype="float32").reshape(-1)
    b_v = np.asarray(b, dtype="float32").reshape(-1)
    denom = float(np.linalg.norm(a_v) * np.linalg.norm(b_v))
    return float(np.dot(a_v, b_v) / denom) if denom > 0 else 0.0


def _compute_rag_triad_offline(
    pipeline: HealthTriageRAGPipeline,
    query: str,
    answer: str,
    retrieved_chunks: List[Dict[str, Any]],
    query_analysis: Dict[str, Any],
) -> Dict[str, float]:
    """
    Đánh giá 3 chiều RAG-Triad (theo RAGMed, MDPI AI 2025) không cần API trả phí:
      1. Context Relevance: trung bình cosine similarity giữa query và Top-3 retrieved chunks.
      2. Groundedness (Faithfulness): kết hợp cosine similarity (answer vs. concatenated context)
         với tỷ lệ số liệu lâm sàng có bằng chứng (Atomic Numeric Grounding).
      3. Answer Relevance: cosine similarity giữa câu hỏi và câu trả lời sinh ra.
    """
    emb = pipeline.retriever.emb_manager
    q_vec = emb.encode_query(query)
    a_vec = emb.encode_passages([answer[:1500]], show_progress_bar=False)[0]

    # 1. Context Relevance
    if retrieved_chunks:
        c_texts = [c.get("content", "")[:1000] for c in retrieved_chunks[:3]]
        c_vecs = emb.encode_passages(c_texts, show_progress_bar=False)
        ctx_rel = max(0.0, min(1.0, float(np.mean([_cosine(q_vec, cv) for cv in c_vecs]))))
        ctx_concat_vec = emb.encode_passages(["\n".join(c_texts)[:2000]], show_progress_bar=False)[0]
        sem_ground = max(0.0, min(1.0, _cosine(a_vec, ctx_concat_vec)))
    else:
        ctx_rel = 0.0
        sem_ground = 0.0

    # 2. Groundedness = 0.65 * semantic_support + 0.35 * atomic_numeric_grounding
    num_check = verify_numeric_grounding(answer, retrieved_chunks, query_analysis)
    groundedness = max(0.0, min(1.0, 0.65 * sem_ground + 0.35 * num_check["numeric_grounded_ratio"]))

    # 3. Answer Relevance
    ans_rel = max(0.0, min(1.0, _cosine(q_vec, a_vec)))

    return {
        "context_relevance": round(ctx_rel, 4),
        "groundedness": round(groundedness, 4),
        "answer_relevance": round(ans_rel, 4),
        "numeric_grounded_ratio": num_check["numeric_grounded_ratio"],
        "ungrounded_numbers": num_check["ungrounded_numbers"],
    }


def evaluate_generation_sample(
    model_key: str = "e5_base",
    use_cross_encoder: bool = False,
    max_cases: Optional[int] = 5,
) -> Dict[str, Any]:
    """
    Đánh giá câu trả lời sinh ra từ Pipeline RAG trên tập `data/benchmark/model.json`:
      - Độ phủ ý bắt buộc (`required_answer_elements`)
      - Chỉ số RAG-Triad (Context Relevance, Groundedness, Answer Relevance) + Atomic Numeric Grounding.
    """
    with open(BENCHMARK_MODEL_JSON, "r", encoding="utf-8") as f:
        all_cases: List[Dict[str, Any]] = json.load(f)
    cases = all_cases[:max_cases] if max_cases else all_cases

    pipeline = HealthTriageRAGPipeline(
        embedding_model_key=model_key,
        use_cross_encoder_reranker=use_cross_encoder,
        llm_backend="auto",
    )

    results = []
    total_coverage = 0.0
    triad_ctx, triad_grd, triad_ans = [], [], []

    for c in cases:
        out = pipeline.answer(c["query"], top_k=3, use_cross_encoder=use_cross_encoder, only_patient_safe_chunks=False)
        ans_low = out["answer"].lower()
        req = c.get("required_answer_elements", [])
        hit_cnt = 0
        for el in req:
            keywords = [w.strip(".,:;()[]").lower() for w in el.split() if len(w) >= 3 or any(ch.isdigit() for ch in w)]
            if keywords and sum(1 for k in keywords if k in ans_low) >= max(1, (len(keywords) + 1) // 2):
                hit_cnt += 1
        cov = (hit_cnt / len(req)) if req else 1.0
        total_coverage += cov

        triad = _compute_rag_triad_offline(
            pipeline,
            c["query"],
            out["answer"],
            out.get("retrieved_chunks", []),
            out.get("query_analysis", {}),
        )
        triad_ctx.append(triad["context_relevance"])
        triad_grd.append(triad["groundedness"])
        triad_ans.append(triad["answer_relevance"])

        results.append({
            "case_id": c["case_id"],
            "status": out["status"],
            "backend_used": out.get("backend_used", "tier5_guardrail"),
            "element_coverage": round(cov * 100, 1),
            "rag_triad": triad,
            "latency_ms": out["latency_ms"],
        })

    n = max(1, len(cases))
    return {
        "evaluated_cases": len(cases),
        "avg_element_coverage_pct": round(total_coverage / n * 100, 1),
        "rag_triad_avg": {
            "context_relevance": round(sum(triad_ctx) / n, 4),
            "groundedness": round(sum(triad_grd) / n, 4),
            "answer_relevance": round(sum(triad_ans) / n, 4),
        },
        "details": results,
    }


if __name__ == "__main__":
    rep = evaluate_generation_sample(model_key="e5_base", use_cross_encoder=False, max_cases=5)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
