import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_EMBEDDING_KEY,
    EMBEDDING_MODELS_CONFIG,
    TIER3_CHUNKS_JSON,
)
from src.embeddings.embedding import EmbeddingModelManager
from src.database.vector_db import LocalVectorStore


def build_vectorstore_for_model(model_key: str = DEFAULT_EMBEDDING_KEY) -> None:
    """
    Đọc toàn bộ 18,394 chunks từ data/chunks/tier3_clinical_knowledge_chunks.json,
    chạy Embedding bằng model tương ứng (ví dụ: e5_base_finetuned) và lưu vào vectorstore/<model_key>/.
    """
    if model_key not in EMBEDDING_MODELS_CONFIG:
        raise ValueError(f"model_key không hợp lệ: {model_key}. Chọn trong: {list(EMBEDDING_MODELS_CONFIG.keys())}")

    cfg = EMBEDDING_MODELS_CONFIG[model_key]
    store = LocalVectorStore(store_name=model_key, store_dir=cfg["vectorstore_subdir"])

    print(f"=== BẮT ĐẦU BUILD VECTORSTORE CHO MODEL: [{model_key}] ===")
    print(f"  + Nguồn Model : {cfg['model_name']}")
    print(f"  + Thư mục lưu : {store.store_dir}")

    # Tải model TRƯỚC khi đọc JSON lớn để tránh phân mảnh bộ nhớ ảo trên Windows (os error 1455)
    import gc
    gc.collect()
    t0 = time.perf_counter()
    emb_manager = EmbeddingModelManager(model_key=model_key)
    load_sec = time.perf_counter() - t0
    print(f"  + Đã tải model ({emb_manager.embedding_dim} chiều) trong {load_sec:.1f}s. Đang nạp chunks...")

    with open(TIER3_CHUNKS_JSON, "r", encoding="utf-8") as f:
        raw_chunks = json.load(f)

    texts_to_encode = []
    metadata_records = []
    for idx, c in enumerate(raw_chunks):
        texts_to_encode.append(f"{c['context_header']}\n{c['content']}")
        metadata_records.append({
            "vector_index": idx,
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "filename": c["filename"],
            "document_title_vi": c.get("document_title_vi", ""),
            "specialty": c["specialty"],
            "topic_title": c["topic_title"],
            "section_category": c["section_category"],
            "section_title": c["section_title"],
            "page_range": c["page_range"],
            "context_header": c["context_header"],
            "content": c["content"],
            "prescription_regimen_restricted": c["safety_metadata"]["prescription_regimen_restricted"],
            "has_red_flag_signals": c["safety_metadata"]["has_red_flag_signals"],
            "mentioned_otc_drugs": c["safety_metadata"]["mentioned_otc_drugs"],
            "mentioned_etc_drugs": c["safety_metadata"]["mentioned_etc_drugs"],
        })
    del raw_chunks
    gc.collect()
    print(f"  + Đang chạy Encode {len(texts_to_encode):,} chunks...")

    t1 = time.perf_counter()
    embeddings = emb_manager.encode_passages(texts_to_encode, show_progress_bar=True)
    enc_sec = time.perf_counter() - t1

    manifest_info = {
        "model_key": model_key,
        "model_name": emb_manager.model_name,
        "device": emb_manager.device,
        "passage_prefix": emb_manager.passage_prefix,
        "query_prefix": emb_manager.query_prefix,
        "max_seq_length": emb_manager.max_seq_length,
        "only_patient_safe_chunks": False,
        "num_vectors": len(metadata_records),
        "embedding_dim": emb_manager.embedding_dim,
        "normalized_l2": True,
        "similarity_metric": "Inner Product (Cosine Similarity)",
        "load_time_seconds": round(load_sec, 2),
        "encode_time_seconds": round(enc_sec, 2),
    }

    store.save_store(embeddings=embeddings, metadata_records=metadata_records, manifest_info=manifest_info)
    print(f"\n==> HOÀN TẤT BUILD VECTORSTORE [{model_key}] trong {enc_sec/60:.2f} phút!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Local FAISS + BM25 VectorStore from Tier 3 Chunks")
    parser.add_argument("--model-key", type=str, default=DEFAULT_EMBEDDING_KEY)
    args = parser.parse_args()
    build_vectorstore_for_model(model_key=args.model_key)
