import math
import re
from typing import List, Dict, Any, Optional
import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL_NAME
from src.database.vector_db import tokenize_vi_medical

# Các mẫu ngôn ngữ nhân-quả & điều kiện lâm sàng (MedCoT-RAG Causal Relevance ψ(d))
CAUSAL_CLINICAL_PATTERNS = [
    (re.compile(r"\b(gây\s+ra|dẫn\s+đến|làm\s+tăng\s+nguy\s+cơ|làm\s+nặng\s+thêm|nguyên\s+nhân|cơ\s+chế)\b", re.I), 1.3),
    (re.compile(r"\b(chống\s+chỉ\s+định|không\s+được\s+dùng|tránh\s+dùng|ngừng\s+thuốc|tạm\s+ngừng|thận\s+trọng)\b", re.I), 1.4),
    (re.compile(r"\b(giảm\s+liều|liều\s+khởi\s+điểm|liều\s+tối\s+đa|liều\s+ban\s+đầu|liều\s+duy\s+trì|khoảng\s+cách)\b", re.I), 1.2),
    (re.compile(r"\b(egfr|mlct|mg/kg|ml/phút|mmol/l|giờ|tương\s+tác|tác\s+dụng\s+phụ|độc\s+tính)\b", re.I), 1.1),
    (re.compile(r"\b(chỉ\s+định\s+khi|tiêu\s+chuẩn|dấu\s+hiệu\s+nguy\s+hiểm|cấp\s+cứu|nhập\s+viện)\b", re.I), 1.2),
]

# Từ khóa trong query báo hiệu câu hỏi cần suy luận nhân-quả / điều kiện / chống chỉ định
CAUSAL_QUERY_INTENT_REGEX = re.compile(
    r"\b(vì\s+sao|tại\s+sao|cơ\s+chế|nguyên\s+nhân|chống\s+chỉ\s+định|tương\s+tác|tác\s+dụng\s+phụ|"
    r"nguy\s+hiểm|điều\s+kiện|khi\s+nào|liều|ngừng|tránh\s+dùng|egfr|mlct|xuất\s+viện)\b",
    re.I,
)


def compute_causal_relevance_score(text: str) -> float:
    """
    Rule-based Clinical Keyword Weighting (lấy cảm hứng từ MedCoT-RAG, arXiv:2508.15849):
      ψ(d) = min(1.0, sum(w_p * I(p in d)) / (1.4 * log(1 + word_count)))
    Chuẩn hóa theo độ dài để tránh thiên vị đoạn văn dài (verbosity bias).
    """
    if not text:
        return 0.0
    words = text.split()
    norm = math.log(1.0 + max(len(words), 10))
    raw_score = 0.0
    for pat, weight in CAUSAL_CLINICAL_PATTERNS:
        matches = pat.findall(text)
        if matches:
            raw_score += weight * min(len(matches), 3)
    return min(1.0, raw_score / (norm * 1.4))


class CrossEncoderReranker:
    """
    Bộ Sắp xếp lại Kết quả (Vòng 2 Reranker):
      - Hỗ trợ Cross-Encoder `BAAI/bge-reranker-v2-m3`.
      - Chế độ CPU nhanh (<2ms): kết hợp Dense + BM25 + Header/Bigram Overlap + Rule-based Clinical Keyword Weighting.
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
            try:
                self.model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                    model_kwargs={"low_cpu_mem_usage": True},
                )
            except OSError as exc:
                print(
                    f"[Cảnh báo Reranker] Không đủ RAM/Pagefile để nạp {self.model_name} ({exc}). "
                    "Tự động chuyển sang CPU Lexical + Clinical Keyword Reranker."
                )
                self.model = None
                self.model_name = None

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 4,
        use_cross_encoder: bool = True,
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        is_causal_q = bool(CAUSAL_QUERY_INTENT_REGEX.search(query or ""))
        causal_w = 0.14 if is_causal_q else 0.06

        if use_cross_encoder and self.model_name:
            self._ensure_loaded()
        if use_cross_encoder and self.model is not None:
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
                psi = compute_causal_relevance_score(c.get("content", ""))
                c["reranker_prob"] = round(ce_p, 4)
                c["causal_score"] = round(psi, 4)
                c["final_score"] = round(0.70 * ce_p + (0.30 - causal_w) * base_sc + causal_w * psi, 4)
        else:
            # Lexical + Clinical Header + MedCoT-RAG Causal Feature Reranker (< 2ms trên CPU)
            q_tokens = set(tokenize_vi_medical(query, include_bigrams=True))
            q_bigrams = {t for t in q_tokens if "_" in t}
            for c in candidates:
                d_sc = c.get("dense_score", 0.0)
                b_sc = c.get("bm25_norm_score", 0.0)
                psi = compute_causal_relevance_score(c.get("content", ""))
                c["causal_score"] = round(psi, 4)
                if q_tokens:
                    hdr_tok = set(tokenize_vi_medical(
                        f"{c.get('document_title_vi', '')} {c.get('topic_title', '')} {c.get('section_title', '')}",
                        include_bigrams=True,
                    ))
                    cnt_tok = set(tokenize_vi_medical(c.get("content", ""), include_bigrams=True))
                    hdr_ov = len(q_tokens & hdr_tok) / len(q_tokens)
                    bg_ov = (len(q_bigrams & (hdr_tok | cnt_tok)) / len(q_bigrams)) if q_bigrams else 0.0
                    c["final_score"] = round(
                        (0.38 - causal_w * 0.5) * d_sc
                        + (0.28 - causal_w * 0.5) * b_sc
                        + 0.20 * hdr_ov
                        + 0.14 * bg_ov
                        + causal_w * psi,
                        4,
                    )
                else:
                    c["final_score"] = round(0.50 * d_sc + 0.40 * b_sc + 0.10 * psi, 4)

        candidates.sort(key=lambda x: x["final_score"], reverse=True)
        return candidates[:top_k]
