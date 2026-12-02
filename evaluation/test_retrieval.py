import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_MODEL_JSON, VECTORSTORE_DIR
from src.retrieval.retriever import MedicalHybridRetriever


def evaluate_retrieval_on_benchmark(
    model_key: str = "bge_m3",
    use_cross_encoder: bool = False,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Đánh giá chất lượng Retrieval (Recall@1, Recall@3, Recall@5, MRR@5)
    trên bộ `data/benchmark/model.json`.
    """
    with open(BENCHMARK_MODEL_JSON, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    store_dir = VECTORSTORE_DIR / model_key
    retriever = MedicalHybridRetriever(
        model_key=model_key,
        embedding_dir=str(store_dir),
        load_reranker_on_init=use_cross_encoder,
    )

    r1, r3, r5 = 0, 0, 0
    mrr_sum = 0.0
    latencies = []

    for c in cases:
        q = c["query"]
        req_elems = [e.lower() for e in c.get("required_answer_elements", [])]
        quotes = [p.get("verbatim_supporting_quote", "").lower()[:50] for p in c.get("ground_truth_passages", [])]

        t0 = time.perf_counter()
        hits = retriever.search_hybrid(
            query=q,
            top_k=top_k,
            enable_rerank=True,
            use_cross_encoder=use_cross_encoder,
            only_patient_safe=False,
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        matched_rank = None
        for idx, h in enumerate(hits, 1):
            txt_low = " ".join(h.get("content", "").lower().split())
            quote_hit = any(qt and qt in txt_low for qt in quotes)
            elem_hit = sum(1 for el in req_elems for w in el.split()[:3] if len(w) > 3 and w in txt_low) >= 2
            if quote_hit or elem_hit:
                matched_rank = idx
                break

        if matched_rank is not None:
            if matched_rank <= 1:
                r1 += 1
            if matched_rank <= 3:
                r3 += 1
            if matched_rank <= 5:
                r5 += 1
            mrr_sum += 1.0 / matched_rank

    n = max(1, len(cases))
    report = {
        "model_key": model_key,
        "use_cross_encoder": use_cross_encoder,
        "total_cases": len(cases),
        "Recall@1": round(r1 / n * 100, 1),
        "Recall@3": round(r3 / n * 100, 1),
        "Recall@5": round(r5 / n * 100, 1),
        "MRR@5": round(mrr_sum / n, 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
    }
    return report


if __name__ == "__main__":
    res = evaluate_retrieval_on_benchmark(model_key="e5_base", use_cross_encoder=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))
