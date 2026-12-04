from typing import List, Optional, Dict, Any
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODELS_CONFIG, DEFAULT_EMBEDDING_KEY


class EmbeddingModelManager:
    """
    Quản lý mô hình tạo Vector Embedding theo đúng kiến trúc dự án:
      - Baseline : intfloat/multilingual-e5-base (hoặc e5_base_finetuned)
      - Candidate: BAAI/bge-m3
      - Phụ trợ  : intfloat/multilingual-e5-small
    Tự động xử lý prefix ("passage: " / "query: ") và chuẩn hóa L2.
    """

    def __init__(
        self,
        model_key: str = DEFAULT_EMBEDDING_KEY,
        custom_model_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.model_key = model_key
        cfg: Dict[str, Any] = EMBEDDING_MODELS_CONFIG.get(model_key, EMBEDDING_MODELS_CONFIG[DEFAULT_EMBEDDING_KEY])
        self.model_name = custom_model_path or cfg["model_name"]
        self.passage_prefix = cfg.get("passage_prefix", "")
        self.query_prefix = cfg.get("query_prefix", "")
        self.batch_size = cfg.get("batch_size", 32)
        self.max_seq_length = cfg.get("max_seq_length", 512)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            model_kwargs={"low_cpu_mem_usage": True},
        )
        self.model.max_seq_length = self.max_seq_length
        self.embedding_dim = int(self.model.get_embedding_dimension())

    def encode_passages(self, texts: List[str], batch_size: Optional[int] = None, show_progress_bar: bool = False) -> np.ndarray:
        """Mã hóa danh sách đoạn văn tài liệu thành ma trận vector float32 chuẩn hóa L2."""
        prefixed = [self.passage_prefix + t.strip() for t in texts]
        embs = self.model.encode(
            prefixed,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_tensor=True,
            convert_to_numpy=False,
        )
        return embs.detach().to(dtype=torch.float32, device="cpu").numpy()

    def encode_query(self, query: str) -> np.ndarray:
        """Mã hóa 1 câu hỏi truy vấn thành vector float32 kích thước (1, dim)."""
        q_input = self.query_prefix + query.strip()
        emb = self.model.encode(
            [q_input],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_tensor=True,
            convert_to_numpy=False,
        )
        return emb.detach().to(dtype=torch.float32, device="cpu").numpy()
