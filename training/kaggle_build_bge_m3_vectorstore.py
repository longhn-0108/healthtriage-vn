# %% [markdown]
# # HealthTriage AI — Build vectorstore `bge_m3_finetuned` trên Kaggle (GPU T4 x2 / P100)
#
# **Chuẩn bị (1 lần, trên máy bạn):**
# 1. Tạo Kaggle Dataset **`healthtriage-chunks`**: upload `data/chunks/tier3_clinical_knowledge_chunks.json`.
# 2. Tạo Kaggle Dataset **`bge-m3-finetuned`**: upload TOÀN BỘ thư mục model fine-tuned
#    (thư mục chứa `config.json`, `modules.json`, `*.safetensors`, tokenizer...; ở máy bạn là `models/embeddings/bge_m3_finetuned`).
#    Nếu bỏ qua bước này, script sẽ dùng `BAAI/bge-m3` gốc (cần bật Internet) -> KHÔNG phải bản fine-tuned.
# 3. Tạo Notebook mới -> Add Input 2 dataset trên -> Settings: Accelerator = GPU (T4 x2 hoặc P100), Internet = On.
# 4. Dán toàn bộ file này vào notebook (mỗi `# %%` là 1 cell) hoặc upload làm script rồi Run All.
#
# **Kết quả:** `/kaggle/working/bge_m3_finetuned.zip` (tab Output) chứa
# `faiss_index.bin`, `embeddings.npy`, `chunks_metadata.json`, `manifest.json`.
# Giải nén vào `healthtriage-vn/vectorstore/bge_m3_finetuned/` (ghi đè). `bm25_index.pkl` sẽ tự rebuild khi chạy app lần đầu.

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "faiss-cpu"], check=True)

# %%
import glob, json, os, re, shutil, time
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer

assert torch.cuda.is_available(), "Chưa bật GPU: Settings -> Accelerator -> GPU T4 x2 / P100"
print("GPU:", torch.cuda.get_device_name(0), "| số GPU:", torch.cuda.device_count())

MODEL_KEY = "bge_m3_finetuned"
OUT_DIR = f"/kaggle/working/{MODEL_KEY}"
MAX_SEQ_LEN = 1024
BATCH_SIZE = 32
os.makedirs(OUT_DIR, exist_ok=True)

# --- Tìm file chunks ---
chunk_hits = glob.glob("/kaggle/input/**/tier3_clinical_knowledge_chunks.json", recursive=True)
assert chunk_hits, "Không thấy tier3_clinical_knowledge_chunks.json trong /kaggle/input (đã Add Input dataset chưa?)"
CHUNKS_PATH = chunk_hits[0]

# --- Tìm model fine-tuned (thư mục có modules.json hoặc config.json + safetensors) ---
MODEL_PATH = None
for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
    d = os.path.dirname(cfg)
    if glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "pytorch_model*.bin")):
        MODEL_PATH = d
        break
USING_FINETUNED = MODEL_PATH is not None
if not USING_FINETUNED:
    print("CẢNH BÁO: không thấy model fine-tuned trong /kaggle/input -> dùng BAAI/bge-m3 GỐC (vectorstore sẽ KHÔNG khớp bge_m3_finetuned).")
    MODEL_PATH = "BAAI/bge-m3"
print("Chunks:", CHUNKS_PATH)
print("Model :", MODEL_PATH, "| fine-tuned:", USING_FINETUNED)

# %%
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    raw_chunks = json.load(f)
print(f"Đã đọc {len(raw_chunks):,} chunks")

# Text đưa vào embedding: giữ ĐÚNG công thức của notebook Colab cũ (context_header + content)
texts = [f"{c['context_header']}\n{c['content']}".strip() for c in raw_chunks]

# Metadata dạng phẳng, đúng schema src/database/vector_db.py & vectorstore cũ
def title_from_filename(fn: str) -> str:
    t = re.sub(r"\.pdf$", "", fn, flags=re.I)
    return re.sub(r"\s+", " ", t.replace("_", " ").replace("-", " ")).strip()

metadata = []
for i, c in enumerate(raw_chunks):
    sm = c.get("safety_metadata", {})
    metadata.append({
        "chunk_id": c["chunk_id"],
        "content": c["content"],
        "context_header": c["context_header"],
        "doc_id": c["doc_id"],
        "document_title_vi": title_from_filename(c["filename"]),
        "filename": c["filename"],
        "has_red_flag_signals": sm.get("has_red_flag_signals", False),
        "mentioned_etc_drugs": sm.get("mentioned_etc_drugs", []),
        "mentioned_otc_drugs": sm.get("mentioned_otc_drugs", []),
        "page_range": c["page_range"],
        "prescription_regimen_restricted": sm.get("prescription_regimen_restricted", False),
        "section_category": c["section_category"],
        "section_title": c["section_title"],
        "specialty": c["specialty"],
        "topic_title": c["topic_title"],
        "vector_index": i,
    })

# %%
t0 = time.perf_counter()
model = SentenceTransformer(MODEL_PATH, device="cuda")
model.half()
model.max_seq_length = MAX_SEQ_LEN

# Sắp theo độ dài để giảm padding -> nhanh hơn; sau đó trả về đúng thứ tự gốc
order = np.argsort([len(t) for t in texts])
embs_sorted = model.encode(
    [texts[i] for i in order],
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,
    show_progress_bar=True,
    convert_to_numpy=True,
)
embs = np.empty_like(embs_sorted, dtype="float32")
embs[order] = embs_sorted.astype("float32")
print("Embeddings:", embs.shape, f"| {time.perf_counter() - t0:.1f}s")

# Kiểm tra sanity
norms = np.linalg.norm(embs, axis=1)
assert embs.shape[0] == len(raw_chunks) and not np.isnan(embs).any(), "Embedding lỗi (NaN/lệch số lượng)"
print(f"Norm min/max: {norms.min():.4f}/{norms.max():.4f}")

# %%
index = faiss.IndexFlatIP(embs.shape[1])
index.add(embs)
with open(f"{OUT_DIR}/faiss_index.bin", "wb") as f:
    f.write(faiss.serialize_index(index).tobytes())
np.save(f"{OUT_DIR}/embeddings.npy", embs)
with open(f"{OUT_DIR}/chunks_metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)

manifest = {
    "model_key": MODEL_KEY,
    "model_name": "models/embeddings/bge_m3_finetuned" if USING_FINETUNED else "BAAI/bge-m3",
    "device": "cuda",
    "passage_prefix": "",
    "query_prefix": "",
    "max_seq_length": MAX_SEQ_LEN,
    "only_patient_safe_chunks": False,
    "num_vectors": int(embs.shape[0]),
    "embedding_dim": int(embs.shape[1]),
    "normalized_l2": True,
    "similarity_metric": "Inner Product (Cosine Similarity)",
    "built_with": "kaggle_build_bge_m3_vectorstore.py",
    "is_finetuned_model": USING_FINETUNED,
    "files": {
        "numpy_embeddings": "embeddings.npy",
        "faiss_index": "faiss_index.bin",
        "metadata": "chunks_metadata.json",
        "bm25_index": "bm25_index.pkl",
    },
}
with open(f"{OUT_DIR}/manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# Smoke test truy xuất nhanh
for q in ["Metformin chống chỉ định khi eGFR bao nhiêu", "dấu hiệu cảnh báo sốt xuất huyết nặng", "ngưỡng chẩn đoán đái tháo đường típ 2"]:
    qv = model.encode([q], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    sc, ix = index.search(qv, 3)
    print(f"\nQ: {q}")
    for s, j in zip(sc[0], ix[0]):
        print(f"  {s:.3f} | {metadata[j]['filename'][:45]} | {metadata[j]['topic_title'][:60]}")

# %%
shutil.make_archive("/kaggle/working/bge_m3_finetuned", "zip", "/kaggle/working", MODEL_KEY)
print("XONG ->", "/kaggle/working/bge_m3_finetuned.zip", f"({os.path.getsize('/kaggle/working/bge_m3_finetuned.zip')/1e6:.0f} MB)")
print("Tải zip ở tab Output, giải nén vào healthtriage-vn/vectorstore/bge_m3_finetuned/ (ghi đè).")
