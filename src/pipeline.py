import time
from typing import Dict, Any, Optional

from src.config import DEFAULT_EMBEDDING_KEY, DEFAULT_TOP_K
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.retriever import MedicalHybridRetriever
from src.generation.prompt import PromptBuilder
from src.generation.generator import MedicalLLMGenerator


class HealthTriageRAGPipeline:
    """
    Pipeline Tổng thể Kết nối Toàn bộ 5 Tầng Dữ liệu & Kiến trúc RAG của HealthTriage AI:
      1. Tầng 5 (QueryProcessor.check_red_flags)      -> Chốt chặn Cờ đỏ Cấp cứu 115 (0ms).
      2. Tầng 1 & 2 (QueryProcessor.detect_drugs)     -> Chốt chặn Thuốc Kê Đơn (ETC) & OTC hợp lệ.
      3. Tầng 4 (QueryProcessor.match_triage)         -> Kịch bản Hỏi bệnh OPQRST & Điều hướng Chuyên khoa.
      4. Tầng 3 (MedicalHybridRetriever.search_hybrid)-> FAISS + BM25 RRF + BAAI/bge-reranker-v2-m3.
      5. Generation (MedicalLLMGenerator)             -> Qwen2.5-3B-Instruct (Local / QLoRA) + Disclaimers.
    """

    def __init__(
        self,
        embedding_model_key: str = DEFAULT_EMBEDDING_KEY,
        embedding_dir: Optional[str] = None,
        use_cross_encoder_reranker: bool = True,
        llm_backend: str = "auto",
        device: Optional[str] = None,
    ):
        self.query_processor = QueryProcessor()
        self.retriever = MedicalHybridRetriever(
            model_key=embedding_model_key,
            embedding_dir=embedding_dir,
            load_reranker_on_init=use_cross_encoder_reranker,
            device=device,
        )
        self.use_cross_encoder_reranker = use_cross_encoder_reranker
        self.prompt_builder = PromptBuilder()
        self.generator = MedicalLLMGenerator(backend=llm_backend)

    def answer(
        self,
        user_query: str,
        top_k: int = DEFAULT_TOP_K,
        only_patient_safe_chunks: bool = False,
        use_cross_encoder: Optional[bool] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # Bước 1: Phân tích câu hỏi qua Tầng 5 (Red-Flag), Tầng 1-2 (OTC/ETC) & Tầng 4 (OPQRST)
        q_analysis = self.query_processor.process_query(user_query)

        # Bước 2: Nếu phát hiện Cờ đỏ Cấp cứu 115 (Tầng 5) -> Ngắt mạch ngay lập tức!
        if q_analysis["red_flag_check"]["is_emergency"]:
            rf = q_analysis["red_flag_check"]
            emergency_msg = self.prompt_builder.format_emergency_115_response(rf)
            return {
                "query": user_query,
                "status": "EMERGENCY_RED_FLAG_115",
                "triage_level": "LEVEL_1_EMERGENCY_115",
                "allow_otc": False,
                "answer": emergency_msg,
                "red_flag_details": rf,
                "retrieved_chunks": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Bước 3: Truy xuất Lai Tầng 3 (dùng normalized_query chỉ chuẩn hóa dấu tiếng Việt, KHÔNG thêm triệu chứng)
        use_ce = self.use_cross_encoder_reranker if use_cross_encoder is None else use_cross_encoder
        search_q = q_analysis.get("normalized_query", user_query)
        retrieved_chunks = self.retriever.search_hybrid(
            query=search_q,
            top_k=top_k,
            enable_rerank=True,
            use_cross_encoder=use_ce,
            only_patient_safe=only_patient_safe_chunks,
        )

        # Bước 4: Xây dựng Prompt và gọi Generator (Qwen2.5-3B-Instruct / Fallback)
        messages = self.prompt_builder.build_rag_messages(
            user_query=user_query,
            query_analysis=q_analysis,
            retrieved_chunks=retrieved_chunks,
        )
        gen_out = self.generator.generate(
            messages=messages,
            query_analysis=q_analysis,
            retrieved_chunks=retrieved_chunks,
        )

        return {
            "query": user_query,
            "status": "OK_RAG_COMPLETED",
            "triage_level": "LEVEL_2_OR_3_CLINICAL_CONSULT" if q_analysis["drug_check"]["has_etc_drug"] else "LEVEL_4_INFO_AND_TRIAGE",
            "allow_otc": not q_analysis["drug_check"]["has_etc_drug"],
            "answer": gen_out["answer"],
            "backend_used": gen_out["backend_used"],
            "query_analysis": q_analysis,
            "retrieved_chunks": retrieved_chunks,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
