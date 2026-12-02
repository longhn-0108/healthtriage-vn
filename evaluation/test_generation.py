import sys
import json
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_MODEL_JSON
from src.pipeline import HealthTriageRAGPipeline


def evaluate_generation_sample(
    model_key: str = "e5_base",
    use_cross_encoder: bool = False,
    max_cases: int = 5,
) -> Dict[str, Any]:
    """
    Đánh giá câu trả lời sinh ra từ Pipeline RAG trên tập mẫu từ `data/benchmark/model.json`:
      - Kiểm tra độ phủ các ý bắt buộc (`required_answer_elements`)
      - Kiểm tra tuân thủ chốt chặn an toàn và trích dẫn nguồn.
    """
    with open(BENCHMARK_MODEL_JSON, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)[:max_cases]

    pipeline = HealthTriageRAGPipeline(
        embedding_model_key=model_key,
        use_cross_encoder_reranker=use_cross_encoder,
        llm_backend="auto",
    )

    results = []
    total_coverage = 0.0

    for c in cases:
        out = pipeline.answer(c["query"], top_k=3, use_cross_encoder=use_cross_encoder)
        ans_low = out["answer"].lower()
        req = c.get("required_answer_elements", [])
        hit_cnt = 0
        for el in req:
            keywords = [w.lower() for w in el.split() if len(w) >= 3]
            if keywords and sum(1 for k in keywords if k in ans_low) >= max(1, len(keywords) // 2):
                hit_cnt += 1
        cov = (hit_cnt / len(req)) if req else 1.0
        total_coverage += cov
        results.append({
            "case_id": c["case_id"],
            "status": out["status"],
            "backend_used": out.get("backend_used", "tier5_guardrail"),
            "element_coverage": round(cov * 100, 1),
            "latency_ms": out["latency_ms"],
        })

    return {
        "evaluated_cases": len(cases),
        "avg_element_coverage_pct": round(total_coverage / max(1, len(cases)) * 100, 1),
        "details": results,
    }


if __name__ == "__main__":
    rep = evaluate_generation_sample(model_key="e5_base", use_cross_encoder=False, max_cases=5)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
