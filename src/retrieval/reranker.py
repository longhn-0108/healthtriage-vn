from typing import List, Dict, Any, Optional
import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL_NAME
from src.database.vector_db import tokenize_vi_medical


class CrossEncoderReranker:
    """
    Bộ Sắp xếp lại Kết quả (Vòng 2 Reranker) sử dụng Cross-Encoder `BAAI/bge-reranker-v2-m3`.
    Hỗ trợ thêm chế độ Lexical/Clinical Feature Rerank nhanh khi tắt Cross-Encoder trên CPU.
    """

    def __init__(
        self,
        model_name: Optional[str] = RERANKER_MODEL_NAME,
        load_on_init: bool = False,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.model: Optional[CrossEncoder] = None
        if load_on_init and model_name:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self.model is None and self.model_name:
            self.model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
                device=self.device,
            )

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 4,
        use_cross_encoder: bool = True,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        if use_cross_encoder and self.model_name:
            self._ensure_loaded()
            pairs = [
                (query, f"{c.get('context_header', '')}\n{c.get('content', '')}")
                for c in candidates
            ]
            logits = self.model.predict(pairs, batch_size=len(pairs), show_progress_bar=False)
            logits = np.asarray(logits, dtype="float32").reshape(-1)
            probs = 1.0 / (1.0 + np.exp(-logits))

            for c, prob in zip(candidates, probs):
                ce_p = float(prob)
                base_sc = 0.55 * c.get("dense_score", 0.0) + 0.45 * c.get("bm25_norm_score", 0.0)
                c["reranker_prob"] = round(ce_p, 4)
                c["final_score"] = round(0.75 * ce_p + 0.25 * base_sc, 4)
        else:
            # Lexical & Clinical Header Feature Reranker (siêu nhẹ < 2ms trên CPU)
            q_tokens = set(tokenize_vi_medical(query, include_bigrams=True))
            q_bigrams = {t for t in q_tokens if "_" in t}
            for c in candidates:
                d_sc = c.get("dense_score", 0.0)
                b_sc = c.get("bm25_norm_score", 0.0)
                if q_tokens:
                    hdr_tok = set(tokenize_vi_medical(
                        f"{c.get('document_title_vi', '')} {c.get('topic_title', '')} {c.get('section_title', '')}",
                        include_bigrams=True,
                    ))
                    cnt_tok = set(tokenize_vi_medical(c.get("content", ""), include_bigrams=True))
                    hdr_ov = len(q_tokens & hdr_tok) / len(q_tokens)
                    bg_ov = (len(q_bigrams & (hdr_tok | cnt_tok)) / len(q_bigrams)) if q_bigrams else 0.0
                    c["final_score"] = round(0.40 * d_sc + 0.30 * b_sc + 0.18 * hdr_ov + 0.12 * bg_ov, 4)
                else:
                    c["final_score"] = round(0.55 * d_sc + 0.45 * b_sc, 4)

        candidates.sort(key=lambda x: x["final_score"], reverse=True)
        return candidates[:top_k]
