import argparse
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_EMBEDDING_KEY


def main():
    parser = argparse.ArgumentParser(description="HealthTriage AI — 5-Tier Vietnamese Medical RAG Entry Point")
    parser.add_argument(
        "--mode",
        choices=["web", "chat", "query", "evaluate", "test", "ingest"],
        default="web",
        help="Chế độ chạy: web (Web UI), chat (terminal), query (hỏi 1 câu), evaluate (đánh giá RAG), test (unit tests), ingest (chunk lại dữ liệu PDF)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Theo hướng dẫn đái tháo đường típ 2, Metformin chống chỉ định ở mức lọc cầu thận eGFR nào?",
        help="Câu hỏi đầu vào khi chạy --mode query",
    )
    parser.add_argument(
        "--model-key",
        type=str,
        default=DEFAULT_EMBEDDING_KEY,
        help="Chọn kho vector: bge_m3 | e5_base | e5_base_finetuned | e5_small",
    )
    parser.add_argument(
        "--use-cross-encoder",
        action="store_true",
        help="Bật Cross-Encoder Reranker BAAI/bge-reranker-v2-m3 ở Vòng 2",
    )
    args = parser.parse_args()

    if args.mode == "test":
        suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_*.py")
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    elif args.mode == "ingest":
        from src.ingestion.chunker import run_full_ingestion

        res = run_full_ingestion()
        print(json.dumps({k: v for k, v in res.items() if k != "docs"}, ensure_ascii=False, indent=2))

    elif args.mode == "evaluate":
        from evaluation.evaluate_rag import evaluate_full_rag_system

        report = evaluate_full_rag_system(
            model_key=args.model_key,
            use_cross_encoder=args.use_cross_encoder,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))

    elif args.mode == "web":
        from app.main import run_web_server

        run_web_server(host="127.0.0.1", port=8000)

    elif args.mode == "chat":
        from app.main import run_interactive_cli

        run_interactive_cli(
            model_key=args.model_key,
            use_cross_encoder=args.use_cross_encoder,
        )

    else:
        from src.pipeline import HealthTriageRAGPipeline

        pipeline = HealthTriageRAGPipeline(
            embedding_model_key=args.model_key,
            use_cross_encoder_reranker=args.use_cross_encoder,
        )
        res = pipeline.answer(args.query, top_k=3)
        print("=" * 85)
        print(f"CÂU HỎI : {res['query']}")
        print(f"TRẠNG THÁI: {res['status']} | Triage: {res['triage_level']} | Độ trễ: {res['latency_ms']} ms")
        print("=" * 85)
        print(res["answer"])


if __name__ == "__main__":
    main()
