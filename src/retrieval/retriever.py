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


class MedicalHybridRetriever:
    """
    Bộ Tìm kiếm Lai (Hybrid Search: FAISS Dense + BM25 Sparse -> Weighted RRF -> CrossEncoderReranker).
    Tương thích với cả `vectorstore/<model_key>` và đường dẫn trực tiếp `embedding_dir`.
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
        candidate_pool: int = DEFAULT_CANDIDATE_POOL,
        rerank_top_n: int = DEFAULT_RERANK_TOP_N,
        dense_weight: float = DENSE_WEIGHT,
        bm25_weight: float = BM25_WEIGHT,
        rrf_k: int = RRF_K,
        enable_rerank: bool = True,
        use_cross_encoder: bool = True,
        specialty_filter: Optional[str] = None,
        section_filter: Optional[str] = None,
        only_patient_safe: bool = False,
    ) -> List[Dict[str, Any]]:
        import re
        clean_search_q = re.sub(r"bước\s*\d+(?:\s*/\s*\d+)?\s*[—–:-]?", " ", query, flags=re.IGNORECASE)
        clean_search_q = re.sub(r"\s+", " ", clean_search_q).strip() or query

        dense_hits = self.search_vector(clean_search_q, top_k=candidate_pool)
        bm25_hits = self.search_bm25(clean_search_q, top_k=candidate_pool)

        dense_score_map = {idx: sc for idx, sc in dense_hits}
        bm25_score_map = {idx: sc for idx, sc in bm25_hits}
        max_bm25 = max(bm25_score_map.values()) if bm25_score_map else 1.0

        rrf_scores: Dict[int, float] = {}
        dense_rank_map: Dict[int, int] = {}
        bm25_rank_map: Dict[int, int] = {}

        # Bộ lọc ngữ cảnh chuyên khoa (Soft Demotion): tránh tài liệu Sản phụ khoa / Hậu sản / Tâm thần
        # lạc vào các câu hỏi phổ thông như "cảm cúm, sốt, chăm sóc tại nhà" khi người dùng không nhắc tới.
        q_low = query.lower()
        has_obgyn_ctx = any(k in q_low for k in (
            "thai", "bầu", "sau sinh", "hậu sản", "sản phụ", "kinh nguyệt", "âm đạo", "âm hộ",
            "cho con bú", "tử cung", "buồng trứng", "tiền sản giật", "sảy thai", "phụ khoa",
        ))
        has_psych_ctx = any(k in q_low for k in (
            "tâm thần", "trầm cảm", "lo âu", "hoang tưởng", "ảo giác", "tự tử", "mất ngủ", "stress", "tâm lý",
        ))
        has_derm_ctx = any(k in q_low for k in (
            "da", "ngứa", "phát ban", "nổi mẩn", "mề đay", "mày đay", "mụn", "chàm", "nấm", "dị ứng", "vảy nến", "bỏng", "loét da",
        ))
        has_peds_ctx = any(k in q_low for k in (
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
        for idx, rrf_sc in prelim:
            item = self.metadata[idx]
            d_score = dense_score_map.get(idx, 0.0)
            b_norm = (bm25_score_map.get(idx, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            candidates.append({
                "chunk_id": item["chunk_id"],
                "vector_index": idx,
                "final_score": round(float(0.55 * d_score + 0.45 * b_norm), 4),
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
