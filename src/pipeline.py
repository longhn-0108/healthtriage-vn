import re
import time
from typing import Dict, Any, List, Optional

from src.config import DEFAULT_EMBEDDING_KEY, DEFAULT_TOP_K
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.retriever import MedicalHybridRetriever
from src.generation.prompt import PromptBuilder
from src.generation.generator import MedicalLLMGenerator
from src.generation.dose_verifier import verify_generated_doses

# Regex trích xuất số liệu liều lượng / ngưỡng lâm sàng để kiểm chứng Grounding hậu sinh (Atomic Fact Check nhẹ)
CLINICAL_NUMBER_REGEX = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:mg/kg|mg|g|mcg|µg|ml/phút|ml|mmol/l|lọ|viên|giờ|ngày|%|°c)\b",
    re.I,
)


def verify_numeric_grounding(
    answer_text: str,
    retrieved_chunks: List[Dict[str, Any]],
    query_analysis: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Lightweight Atomic Numeric Grounding Check:
    Kiểm tra các con số định lượng lâm sàng (mg, ml, eGFR, giờ...) trong câu trả lời có tồn tại
    trong ngữ cảnh RAG / Dược thư Quốc gia hay không (chống ảo giác liều lượng).
    """
    if not answer_text:
        return {"checked_numbers": [], "ungrounded_numbers": [], "numeric_grounded_ratio": 1.0}

    evidence_parts = [c.get("content", "") for c in retrieved_chunks]
    for d in query_analysis.get("drug_check", {}).get("mentioned_drugs", []):
        secs = d.get("sections", {})
        evidence_parts.extend(str(v) for v in secs.values() if v)
    evidence_blob = " ".join(evidence_parts).lower()
    # Chuẩn hóa nhẹ dấu cách quanh đơn vị
    evidence_norm = re.sub(r"\s+", "", evidence_blob)

    found = CLINICAL_NUMBER_REGEX.findall(answer_text)
    if not found:
        return {"checked_numbers": [], "ungrounded_numbers": [], "numeric_grounded_ratio": 1.0}

    ungrounded = []
    for num_expr in found:
        expr_norm = re.sub(r"\s+", "", num_expr.lower())
        num_only = re.match(r"\d+(?:[.,]\d+)?", expr_norm)
        num_token = num_only.group(0) if num_only else expr_norm
        # Chấp nhận nếu cả cụm hoặc con số cốt lõi xuất hiện trong bằng chứng
        if expr_norm not in evidence_norm and num_token not in evidence_blob:
            if num_expr not in ungrounded:
                ungrounded.append(num_expr)

    grounded_cnt = max(0, len(found) - len(ungrounded))
    return {
        "checked_numbers": found,
        "ungrounded_numbers": ungrounded,
        "numeric_grounded_ratio": round(grounded_cnt / max(1, len(found)), 3),
    }


class HealthTriageRAGPipeline:
    """
    Pipeline Tổng thể HealthTriage AI (Safety-First Hybrid Medical RAG & Triage):
      0. Tầng 0 (Regex Gating & Profile)               -> Bỏ qua retrieval với câu xã giao; gắn hồ sơ sớm.
      1. Tầng 5 (QueryProcessor.check_red_flags)       -> NegEx Scope Parser -> Ngắt mạch Cấp cứu 115 (0ms).
      2. Tầng 1 & 2 (QueryProcessor.detect_drugs)      -> Chặn ETC, kiểm tra đường dùng OTC, Double-Dosing & Profile Contraindications.
      3. Tầng 4 (QueryProcessor.match_triage)          -> Phân độ ESI 1–5 + OPQRST Clarification Check.
      4. Tầng 3 (MedicalHybridRetriever.search_hybrid) -> FAISS + BM25 RRF + Profile-Aware Soft Demotion + Rule-based Clinical Keyword Weighting + Evidence Gate.
      5. Generation (MedicalLLMGenerator)              -> Qwen2.5-7B-Instruct (Prompt-Grounded) + Atomic Numeric & Dose Verification.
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

    @staticmethod
    def build_multiturn_retrieval_query(
        current_retrieval_q: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Multi-turn Query Concatenation (lấy cảm hứng từ MRD-RAG): ghép tối đa 2 lượt lời khai gần nhất."""
        if not chat_history:
            return current_retrieval_q
        prev_user_msgs = [
            h.get("content", "").strip()
            for h in chat_history
            if h.get("role") == "user" and h.get("content", "").strip()
        ][-2:]
        if not prev_user_msgs:
            return current_retrieval_q
        return " | ".join(prev_user_msgs + [current_retrieval_q])

    def answer(
        self,
        user_query: str,
        top_k: int = DEFAULT_TOP_K,
        only_patient_safe_chunks: bool = False,
        use_cross_encoder: Optional[bool] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()

        # Bước 1: Phân tích câu hỏi + hồ sơ qua Tầng 0, Tầng 5, Tầng 1-2 và Tầng 4
        q_analysis = self.query_processor.process_query(user_query, user_profile=user_profile)
        esi_triage = q_analysis.get("esi_triage") or {}
        esi_level = esi_triage.get("esi_level", 4)
        esi_to_legacy = {
            1: "LEVEL_1_EMERGENCY_115",
            2: "LEVEL_2_HIGH_RISK_CLINICAL",
            3: "LEVEL_3_CLINICAL_CONSULT",
            4: "LEVEL_4_INFO_AND_TRIAGE",
            5: "LEVEL_5_INFO_ONLY",
        }

        # Bước 1b: Regex Chitchat Gating (0ms) cho câu xã giao / cảm ơn ngắn
        if q_analysis.get("is_chitchat"):
            return {
                "query": user_query,
                "status": "CHITCHAT_GATED",
                "triage_level": esi_to_legacy.get(esi_level, "LEVEL_5_INFO_ONLY"),
                "esi_triage": esi_triage,
                "allow_otc": False,
                "answer": self.prompt_builder.format_chitchat_response(user_query),
                "backend_used": "Rule-based Gating (0ms)",
                "query_analysis": q_analysis,
                "retrieved_chunks": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Bước 2: Nếu phát hiện Cờ đỏ Cấp cứu 115 (Tầng 5) -> Ngắt mạch ngay lập tức!
        if q_analysis["red_flag_check"]["is_emergency"]:
            rf = q_analysis["red_flag_check"]
            emergency_msg = self.prompt_builder.format_emergency_115_response(rf)
            return {
                "query": user_query,
                "status": "EMERGENCY_RED_FLAG_115",
                "triage_level": "LEVEL_1_EMERGENCY_115",
                "esi_triage": esi_triage,
                "allow_otc": False,
                "answer": emergency_msg,
                "red_flag_details": rf,
                "retrieved_chunks": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Bước 3: Truy xuất Lai Tầng 3 + Cổng Đủ Bằng Chứng (Evidence Gate)
        use_ce = self.use_cross_encoder_reranker if use_cross_encoder is None else use_cross_encoder
        base_search_q = q_analysis.get("retrieval_query") or q_analysis.get("normalized_query", user_query)
        search_q = self.build_multiturn_retrieval_query(base_search_q, chat_history=chat_history)
        retrieved_chunks = self.retriever.search_hybrid(
            query=search_q,
            top_k=top_k,
            enable_rerank=True,
            use_cross_encoder=use_ce,
            only_patient_safe=only_patient_safe_chunks,
            user_profile=user_profile,
        )
        evidence_gate = self.retriever.evaluate_evidence_sufficiency(
            retrieved_chunks,
            query_analysis=q_analysis,
        )
        effective_chunks = evidence_gate["filtered_chunks"]

        # Bước 4: Xây dựng Prompt và gọi Generator (Qwen2.5-7B-Instruct Prompt-Grounded / Fallback)
        messages = self.prompt_builder.build_rag_messages(
            user_query=user_query,
            query_analysis=q_analysis,
            retrieved_chunks=effective_chunks,
            chat_history=chat_history,
        )
        gen_out = self.generator.generate(
            messages=messages,
            query_analysis=q_analysis,
            retrieved_chunks=effective_chunks,
        )

        # Bước 5: Kiểm chứng số liệu & liều lượng hậu sinh (Dose Verifier có quy đổi g <-> mg + Numeric Grounding)
        grounding = verify_numeric_grounding(gen_out["answer"], effective_chunks, q_analysis)
        dose_check = verify_generated_doses(
            gen_out["answer"],
            effective_chunks,
            q_analysis.get("drug_check", {}).get("mentioned_drugs", []),
        )
        final_answer = gen_out["answer"]
        if not evidence_gate["has_sufficient_evidence"]:
            final_answer = (
                final_answer
                + "\n\n⚠️ *Lưu ý bằng chứng: Không tìm thấy đoạn phác đồ đạt ngưỡng tin cậy cao cho câu hỏi này; vui lòng tham khảo trực tiếp bác sĩ hoặc dược sĩ.*"
            )
        if not dose_check["verified"] and dose_check.get("warning_note"):
            final_answer = final_answer + dose_check["warning_note"]

        clin_critical = bool((q_analysis.get("clinical_safety") or {}).get("has_critical_warning", False))
        return {
            "query": user_query,
            "status": "OK_RAG_COMPLETED",
            "triage_level": esi_to_legacy.get(esi_level, "LEVEL_4_INFO_AND_TRIAGE"),
            "esi_triage": esi_triage,
            "allow_otc": (not q_analysis["drug_check"]["has_etc_drug"]) and (not q_analysis["drug_check"].get("has_double_dosing", False)) and (not clin_critical),
            "answer": final_answer,
            "backend_used": gen_out["backend_used"],
            "query_analysis": q_analysis,
            "retrieved_chunks": effective_chunks,
            "evidence_sufficiency": {
                "has_sufficient_evidence": evidence_gate["has_sufficient_evidence"],
                "kept_chunks": len(effective_chunks),
                "total_retrieved": len(retrieved_chunks),
            },
            "numeric_grounding": grounding,
            "dose_verification": dose_check,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
