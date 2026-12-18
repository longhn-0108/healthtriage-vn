import os
import re
import json
import time
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from src.config import VECTORSTORE_DIR, DEFAULT_EMBEDDING_KEY

# Từ dừng tiếng Việt cơ bản cho BM25
VIETNAMESE_STOPWORDS = {
    "là", "và", "của", "có", "được", "trong", "cho", "với", "các", "những",
    "một", "này", "đó", "khi", "thì", "mà", "ở", "tại", "về", "như", "do",
    "để", "từ", "theo", "hay", "hoặc", "nếu", "nhưng", "vì", "ra", "vào",
    "lên", "xuống", "rất", "quá", "lắm", "nào", "sao", "thế", "nhỉ", "ạ",
    "ơi", "mình", "tôi", "em", "bác", "sĩ", "hỏi", "bị", "cần"
}


def tokenize_vi_medical(text: str, include_bigrams: bool = True) -> List[str]:
    """Tách từ tiếng Việt kết hợp Unigram + Bigram cho BM25 y khoa."""
    if not text:
        return []
    words = re.findall(r"[a-zA-Z0-9àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]+", text.lower())
    unigrams = [w for w in words if w not in VIETNAMESE_STOPWORDS and len(w) > 1]
    if not include_bigrams or len(words) < 2:
        return unigrams
    bigrams = [
        f"{words[i]}_{words[i+1]}"
        for i in range(len(words) - 1)
        if words[i] not in VIETNAMESE_STOPWORDS or words[i + 1] not in VIETNAMESE_STOPWORDS
    ]
    return unigrams + bigrams


class LocalVectorStore:
    """
    Quản lý kết nối, lưu trữ và truy vấn kho Vector (FAISS IndexFlatIP) + Sparse (BM25Okapi)
    tại thư mục `vectorstore/<store_name>/`.
    """

    def __init__(self, store_name: str = DEFAULT_EMBEDDING_KEY, store_dir: Optional[Path] = None):
        self.store_name = store_name
        self.store_dir = Path(store_dir) if store_dir else (VECTORSTORE_DIR / store_name)
        self.manifest_path = self.store_dir / "manifest.json"
        self.faiss_path = self.store_dir / "faiss_index.bin"
        self.npy_path = self.store_dir / "embeddings.npy"
        self.meta_path = self.store_dir / "chunks_metadata.json"
        self.bm25_path = self.store_dir / "bm25_index.pkl"

        self.manifest: Dict[str, Any] = {}
        self.metadata: List[Dict[str, Any]] = []
        self.faiss_index: Optional[faiss.Index] = None
        self.bm25: Optional[BM25Okapi] = None

        if self.exists():
            self.load()

    def exists(self) -> bool:
        return self.faiss_path.exists() and self.meta_path.exists()

    def load(self) -> None:
        if self.manifest_path.exists():
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                self.manifest = json.load(f)
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        with open(self.faiss_path, "rb") as f:
            buf = np.frombuffer(f.read(), dtype=np.uint8)
        self.faiss_index = faiss.deserialize_index(buf)

        if not self.bm25_path.exists():
            self.build_and_save_bm25()
        else:
            with open(self.bm25_path, "rb") as f:
                self.bm25 = pickle.load(f)
            # Tự kiểm tra đồng bộ số lượng chunk giữa BM25 và metadata/FAISS (chống silent index misalignment)
            bm25_size = getattr(self.bm25, "corpus_size", -1)
            if bm25_size != len(self.metadata):
                print(
                    f"[VectorStore] Cảnh báo lệch chỉ mục BM25 ({bm25_size}) != metadata ({len(self.metadata)}). "
                    "Đang tự động rebuild bm25_index.pkl..."
                )
                self.build_and_save_bm25()

    def build_and_save_bm25(self) -> Path:
        t0 = time.perf_counter()
        corpus_tokens = []
        for item in self.metadata:
            doc_title = item.get("document_title_vi", "")
            header = item.get("context_header", "")
            content = item.get("content", "")
            full_text = f"{doc_title} {header}\n{header}\n{content}"
            corpus_tokens.append(tokenize_vi_medical(full_text, include_bigrams=True))

        self.bm25 = BM25Okapi(corpus_tokens)
        with open(self.bm25_path, "wb") as f:
            pickle.dump(self.bm25, f, protocol=pickle.HIGHEST_PROTOCOL)
        elapsed = time.perf_counter() - t0
        print(f"[VectorStore] Đã tạo bm25_index.pkl cho {len(self.metadata):,} chunks trong {elapsed:.2f}s.")
        return self.bm25_path

    def save_store(
        self,
        embeddings: np.ndarray,
        metadata_records: List[Dict[str, Any]],
        manifest_info: Dict[str, Any],
    ) -> None:
        os.makedirs(self.store_dir, exist_ok=True)
        embeddings = np.asarray(embeddings, dtype="float32")
        np.save(str(self.npy_path), embeddings)

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)
        with open(self.faiss_path, "wb") as f:
            f.write(faiss.serialize_index(self.faiss_index).tobytes())

        self.metadata = metadata_records
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata_records, f, ensure_ascii=False, indent=2)

        self.build_and_save_bm25()

        self.manifest = manifest_info
        self.manifest["files"] = {
            "numpy_embeddings": "embeddings.npy",
            "faiss_index": "faiss_index.bin",
            "metadata": "chunks_metadata.json",
            "bm25_index": "bm25_index.pkl",
        }
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, ensure_ascii=False, indent=2)

    def search_dense(self, query_vec: np.ndarray, top_k: int = 30) -> List[Tuple[int, float]]:
        if self.faiss_index is None:
            return []
        scores, indices = self.faiss_index.search(np.asarray(query_vec, dtype="float32"), top_k)
        return [(int(idx), float(sc)) for idx, sc in zip(indices[0], scores[0]) if idx >= 0]

    def search_sparse_bm25(self, query_text: str, top_k: int = 30) -> List[Tuple[int, float]]:
        if self.bm25 is None:
            return []
        q_tokens = tokenize_vi_medical(query_text, include_bigrams=True)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_idxs = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_idxs if scores[idx] > 0]
