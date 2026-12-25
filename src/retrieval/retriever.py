from pathlib import Path
from typing import List, Dict, Any, Optional

from src.config import (
    DEFAULT_EMBEDDING_KEY,
    EMBEDDING_MODELS_CONFIG,
    RERANKER_MODEL_NAME,
    DEFAULT_TOP_K,
    DEFAULT_CANDIDATE_POOL,
    DEFAULT_RERANK_TOP_N,
    DENSE_WEIGHT,
    BM25_WEIGHT,
    RRF_K,
)
from src.embeddings.embedding import EmbeddingModelManager
from src.database.vector_db import LocalVectorStore, tokenize_vi_medical
from src.retrieval.reranker import CrossEncoderReranker

# Tham số Hybrid RRF tối ưu cho kho 20.432 chunks (lấy từ src/config.py)
_USE_ENV_WEIGHTS = (DENSE_WEIGHT != 0.5 or BM25_WEIGHT != 0.5)
OPTIMIZED_DENSE_WEIGHT = DENSE_WEIGHT if _USE_ENV_WEIGHTS else 0.35
OPTIMIZED_BM25_WEIGHT = BM25_WEIGHT if _USE_ENV_WEIGHTS else 0.65
OPTIMIZED_CANDIDATE_POOL = max(DEFAULT_CANDIDATE_POOL, 40)
OPTIMIZED_RERANK_TOP_N = max(DEFAULT_RERANK_TOP_N, 12)


class MedicalHybridRetriever:
    """
    Bộ Tìm kiếm Lai (Hybrid Search: FAISS Dense + BM25 Sparse -> Weighted RRF -> MedCoT-RAG Causal Reranker).
    Hỗ trợ Profile-Aware Soft Demotion (không phạt nhầm Sản/Nhi khi hồ sơ người bệnh là thai phụ / trẻ em).
    """

    def __init__(
        self,
        model_key: str = DEFAULT_EMBEDDING_KEY,
        embedding_dir: Optional[str] = None,
        reranker_model_name: Optional[str] = RERANKER_MODEL_NAME,
        load_reranker_on_init: bool = False,
        device: Optional[str] = None,
        custom_embedding_model_path: Optional[str] = None,
    ):
        if embedding_dir:
            store_path = Path(embedding_dir)
            inferred_key = store_path.name
            self.vector_store = LocalVectorStore(store_name=inferred_key, store_dir=store_path)
            manifest_model = self.vector_store.manifest.get("model_name")
        else:
            self.vector_store = LocalVectorStore(store_name=model_key)
            manifest_model = self.vector_store.manifest.get("model_name")

        self.manifest = self.vector_store.manifest
        self.metadata = self.vector_store.metadata
        self.faiss_index = self.vector_store.faiss_index
        self.bm25 = self.vector_store.bm25

        if not self.vector_store.exists() or self.faiss_index is None or not self.metadata:
            available = sorted(p.name for p in self.vector_store.store_dir.parent.iterdir() if p.is_dir()) if self.vector_store.store_dir.parent.exists() else []
            raise FileNotFoundError(
                f"Không tìm thấy VectorStore hợp lệ tại '{self.vector_store.store_dir}' (model_key='{model_key}'). "
                f"Các VectorStore hiện có: {available}. "
                "Kiểm tra lại biến EMBEDDING_MODEL_KEY trong file .env hoặc truyền --model-key bge_m3."
            )

        resolved_custom_path = custom_embedding_model_path or (
            None if model_key in EMBEDDING_MODELS_CONFIG else manifest_model
        )
        self.emb_manager = EmbeddingModelManager(
            model_key=model_key,
            custom_model_path=resolved_custom_path,
            device=device,
        )
        # Đồng bộ query_prefix từ manifest nếu có
        if "query_prefix" in self.manifest:
            self.emb_manager.query_prefix = self.manifest["query_prefix"]

        self.model_name = self.emb_manager.model_name
        self.reranker_model_name = reranker_model_name
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model_name,
            load_on_init=load_reranker_on_init,
            device=device,
        )

    def _passes_filter(
        self,
        item: Dict[str, Any],
        specialty_filter: Optional[str] = None,
        section_filter: Optional[str] = None,
        only_patient_safe: bool = False,
    ) -> bool:
        if only_patient_safe and item.get("prescription_regimen_restricted", False):
            return False
        if specialty_filter and specialty_filter.lower() not in item.get("specialty", "").lower():
            return False
        if section_filter and item.get("section_category") != section_filter:
            return False
        return True

    def search_vector(self, query: str, top_k: int = 30) -> List[tuple]:
        q_vec = self.emb_manager.encode_query(query)
        return self.vector_store.search_dense(q_vec, top_k=top_k)

    def search_bm25(self, query: str, top_k: int = 30) -> List[tuple]:
        return self.vector_store.search_sparse_bm25(query, top_k=top_k)

    def search_hybrid(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_pool: int = OPTIMIZED_CANDIDATE_POOL,
        rerank_top_n: int = OPTIMIZED_RERANK_TOP_N,
        dense_weight: float = OPTIMIZED_DENSE_WEIGHT,
        bm25_weight: float = OPTIMIZED_BM25_WEIGHT,
        rrf_k: int = RRF_K,
        enable_rerank: bool = True,
        use_cross_encoder: bool = True,
        specialty_filter: Optional[str] = None,
        section_filter: Optional[str] = None,
        only_patient_safe: bool = False,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        import re
        clean_search_q = re.sub(r"bước\s*\d+(?:\s*/\s*\d+)?\s*[—–:-]?", " ", query, flags=re.IGNORECASE)
        clean_search_q = re.sub(r"\s+", " ", clean_search_q).strip() or query

        dense_hits = self.search_vector(clean_search_q, top_k=candidate_pool) if dense_weight > 0 else []
        bm25_hits = self.search_bm25(clean_search_q, top_k=candidate_pool) if bm25_weight > 0 else []

        dense_score_map = {idx: sc for idx, sc in dense_hits}
        bm25_score_map = {idx: sc for idx, sc in bm25_hits}
        max_bm25 = max(bm25_score_map.values()) if bm25_score_map else 1.0

        rrf_scores: Dict[int, float] = {}
        dense_rank_map: Dict[int, int] = {}
        bm25_rank_map: Dict[int, int] = {}

        # Bộ lọc ngữ cảnh chuyên khoa (Profile-Aware Soft Demotion)
        q_low = query.lower()
        prof = user_profile if (user_profile and not user_profile.get("skipped_profile")) else {}
        prof_preg = (prof.get("pregnancy_status") or "").lower()
        prof_age = prof.get("age")
        prof_cond = (prof.get("underlying_conditions") or "").lower()
        ctx_text = f"{q_low} {prof_preg} {prof_cond}"

        has_obgyn_ctx = any(k in ctx_text for k in (
            "thai", "bầu", "sau sinh", "hậu sản", "sản phụ", "sản giật", "tiền sản giật",
            "kinh nguyệt", "rong kinh", "rong huyết", "chu kỳ kinh", "mãn kinh",
            "âm đạo", "âm hộ", "sinh dục", "cho con bú", "tử cung", "buồng trứng", "phần phụ",
            "sảy thai", "phụ khoa", "đẻ non", "non tháng", "sơ sinh", "chuyển dạ", "sau đẻ",
            "băng huyết", "rau tiền đạo", "nhau tiền đạo", "vỡ ối", "nguyên bào nuôi",
            "tuyến vú", "ngừa thai", "tránh thai", "estrogen", "progestin",
        ))
        has_psych_ctx = any(k in ctx_text for k in (
            "tâm thần", "trầm cảm", "lo âu", "hoang tưởng", "ảo giác", "tự tử", "mất ngủ", "stress", "tâm lý",
        ))
        has_derm_ctx = any(k in ctx_text for k in (
            "da", "ngứa", "phát ban", "nổi mẩn", "mề đay", "mày đay", "mụn", "chàm", "nấm", "dị ứng", "vảy nến", "bỏng", "loét da",
        ))
        has_peds_ctx = (isinstance(prof_age, (int, float)) and prof_age < 12) or any(k in ctx_text for k in (
            "trẻ em", "trẻ nhỏ", "bé", "nhi", "sơ sinh", "tháng tuổi", "con tôi", "cháu nhỏ",
        ))

        def _context_penalty(item: Dict[str, Any]) -> float:
            sp = (item.get("specialty") or "").lower()
            title = (item.get("document_title_vi") or "").lower()
            txt_head = (item.get("content") or "")[:300].lower()
            if not has_obgyn_ctx and (
                "sản" in sp or "phụ khoa" in sp or "hậu sản" in txt_head or "âm hộ" in txt_head or "đầu vú" in txt_head
            ):
                return 0.25
            if not has_psych_ctx and ("tâm thần" in sp or "tâm thần" in title):
                return 0.30
            if not has_derm_ctx and ("da liễu" in sp or "da liễu" in title or "da-lieu" in title):
                return 0.35
            if not has_peds_ctx and ("nhi khoa" in sp or "trẻ em" in title):
                return 0.30
            return 1.0

        for rank, (idx, _) in enumerate(dense_hits, 1):
            if idx < len(self.metadata) and self._passes_filter(self.metadata[idx], specialty_filter, section_filter, only_patient_safe):
                dense_rank_map[idx] = rank
                pen = _context_penalty(self.metadata[idx])
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + pen * dense_weight * (1.0 / (rrf_k + rank))

        for rank, (idx, _) in enumerate(bm25_hits, 1):
            if idx < len(self.metadata) and self._passes_filter(self.metadata[idx], specialty_filter, section_filter, only_patient_safe):
                bm25_rank_map[idx] = rank
                pen = _context_penalty(self.metadata[idx])
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + pen * bm25_weight * (1.0 / (rrf_k + rank))

        prelim = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:max(rerank_top_n, top_k)]
        candidates = []
        w_sum = (dense_weight + bm25_weight) if (dense_weight + bm25_weight) > 0 else 1.0
        for idx, rrf_sc in prelim:
            item = self.metadata[idx]
            d_score = dense_score_map.get(idx, 0.0)
            b_norm = (bm25_score_map.get(idx, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            candidates.append({
                "chunk_id": item["chunk_id"],
                "doc_id": item.get("doc_id", ""),
                "filename": item.get("filename", ""),
                "vector_index": idx,
                "final_score": round(float((dense_weight * d_score + bm25_weight * b_norm) / w_sum), 4),
                "reranker_prob": None,
                "rrf_score": round(float(rrf_sc), 5),
                "dense_score": round(float(d_score), 4),
                "bm25_norm_score": round(float(b_norm), 4),
                "dense_rank": dense_rank_map.get(idx, None),
                "bm25_rank": bm25_rank_map.get(idx, None),
                "specialty": item["specialty"],
                "document_title_vi": item.get("document_title_vi", ""),
                "topic_title": item["topic_title"],
                "section_category": item["section_category"],
                "section_title": item["section_title"],
                "page_range": item["page_range"],
                "context_header": item["context_header"],
                "content": item["content"],
                "prescription_regimen_restricted": item.get("prescription_regimen_restricted", False),
                "has_red_flag_signals": item.get("has_red_flag_signals", False),
            })

        if enable_rerank:
            return self.reranker.rerank(query, candidates, top_k=top_k, use_cross_encoder=use_cross_encoder)
        return candidates[:top_k]

    @staticmethod
    def evaluate_evidence_sufficiency(
        chunks: List[Dict[str, Any]],
        query_analysis: Optional[Dict[str, Any]] = None,
        min_final_score: float = 0.35,
        min_dense_score: float = 0.35,
    ) -> Dict[str, Any]:
        """Cổng Đủ Bằng Chứng (Evidence Gate): lọc bỏ các chunk điểm quá thấp để chống ảo giác."""
        mentioned_drugs = ((query_analysis or {}).get("drug_check") or {}).get("mentioned_drugs", [])
        filtered = [
            c for c in (chunks or [])
            if float(c.get("final_score", 0.0)) >= min_final_score or float(c.get("dense_score", 0.0)) >= min_dense_score
        ]
        has_sufficient = bool(filtered) or bool(mentioned_drugs)
        return {
            "has_sufficient_evidence": has_sufficient,
            "filtered_chunks": filtered,
        }
