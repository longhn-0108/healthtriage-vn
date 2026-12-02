# HealthTriage AI — Hệ thống RAG Y khoa 5 Tầng & Phân loại Triệu chứng An toàn (Tiếng Việt)

> **Lưu ý an toàn y khoa:** HealthTriage AI là công cụ hỗ trợ cung cấp thông tin sức khỏe ban đầu dựa trên tài liệu chính thống của Bộ Y tế và Dược thư Quốc gia Việt Nam. Ứng dụng **không chẩn đoán bệnh, không kê đơn thuốc** và **không thay thế thăm khám của bác sĩ / dược sĩ**.

---

## 1. Giới thiệu Tổng quan

**HealthTriage AI** là hệ thống **Closed-domain Medical RAG** chạy cục bộ (local-first, hỗ trợ CPU 16GB RAM với Ollama), được thiết kế nhằm giải quyết 3 bài toán cốt lõi trong tư vấn sức khỏe tiếng Việt:

1. **An toàn cấp cứu tuyệt đối (0ms):** Tự động phát hiện 10 nhóm dấu hiệu **Cờ đỏ 115** (đau thắt ngực/ACS, đột quỵ FAST, suy hô hấp, phản vệ, xuất huyết nặng, co giật...) kèm bộ lọc phủ định (*negation guardrail*), bỏ qua LLM để cảnh báo gọi 115 ngay lập tức.
2. **Chốt chặn thuốc Kê đơn (ETC) & Không kê đơn (OTC):** Đối chiếu trực tiếp với **Danh mục OTC Cục Quản lý Dược (5.232 thuốc)** và **Dược thư Quốc gia Việt Nam (684 chuyên luận)** — khóa tuyệt đối việc tự ý khuyên mua hoặc chia liều thuốc kê đơn (ETC), đồng thời cung cấp liều chuẩn & chống chỉ định cho thuốc OTC hợp lệ.
3. **Truy hồi chính xác & Trích nguồn kiểm chứng được:** Kết hợp **Hybrid Search (`FAISS Dense + BM25 Sparse → Weighted RRF`)**, **Embedding đã Fine-tune (`e5_base_finetuned`)**, **Bộ lọc ngữ cảnh chuyên khoa** (chặn tài liệu Sản phụ khoa / Nhi khoa / Tâm thần / Da liễu lạc đề) và **mở thẳng file PDF gốc của Bộ Y tế tới đúng số trang**.

---

## 2. Kiến trúc Luồng Xử lý 5 Tầng

```text
Người dùng đặt câu hỏi (Tiếng Việt có dấu / không dấu) + Hồ sơ tùy chọn (Tuổi, Giới tính, Bệnh nền)
        │
        ▼
[1] Tiền xử lý & Chuẩn hóa (query_processor.py)
    ├── Chuẩn hóa tiếng Việt không dấu (không bịa thêm triệu chứng)
    ├── Tầng 5: Quét Cờ đỏ Cấp cứu 115 + Negation Guard ──► NẾU NGUY HIỂM ──► Cảnh báo 115 (0ms, không qua LLM)
    ├── Chốt chặn Ngoài phạm vi (Trend / Dịch mới thời gian thực) ──► Trả lời trung thực (0ms, không gắn nguồn ảo)
    └── Tầng 1–2 & 4: Nhận diện thuốc OTC/ETC + Kịch bản OPQRST + Tự động nạp Dược thư OTC cho triệu chứng
        │
        ▼
[2] Truy hồi Lai — Hybrid Retrieval (retriever.py)
    ├── FAISS Dense (e5_base_finetuned / bge_m3) + BM25 Sparse (Unigram/Bigram y khoa)
    ├── Weighted RRF + Bộ lọc Ngữ cảnh Chuyên khoa (chống rò liều Nhi khoa / Hậu sản / Da liễu)
    └── (Tùy chọn) Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
        │
        ▼
[3] Sinh câu trả lời An toàn — Grounded Generation (prompt.py + generator.py)
    ├── LLM Qwen2.5-3B-Instruct (Ollama Streaming / QLoRA GGUF)
    ├── Cấu trúc chuẩn 3 phần: (1) Giải đáp trực tiếp • (2) Việc nên làm & An toàn • (3) Khi nào đi khám
    ├── Bộ ngắt vòng lặp câu + Bộ lọc CJK 100% tiếng Việt
    └── Chỉ hiển thị chip trích dẫn Bộ Y tế SAU KHI trả lời hoàn tất & xác thực liên quan
```

---

## 3. Kho Dữ liệu Y khoa 5 Tầng (Đã làm sạch & kiểm định)

| Tầng | Nội dung | Quy mô | Vị trí lưu trữ |
| :--- | :--- | :--- | :--- |
| **Tầng 1** | Danh mục Thuốc Không Kê Đơn (OTC) Cục Quản lý Dược (Thông tư 07/2017/TT-BYT) | **5.232** thuốc OTC (100% NFC Unicode) | `data/raw/dav_otc/` |
| **Tầng 2** | Dược thư Quốc gia Việt Nam (Chỉ định, Chống chỉ định, Thận trọng, ADR, Tương tác, Liều dùng) | **684** chuyên luận (**591 ETC**, **93 OTC**) | `data/chunks/tier2_formulary_monographs.json` |
| **Tầng 3** | Phác đồ Bộ Y tế & Giáo trình Đại học Y Hà Nội / Huế (64 PDF Digital Text, 0 lỗi font TCVN3/PUA) | **18.394** chunks (14.461 an toàn bệnh nhân) | `data/chunks/tier3_clinical_knowledge_chunks.json` |
| **Tầng 4** | Kịch bản Hỏi bệnh Chủ động OPQRST 6 bước, Phân tầng nguy cơ 4 mức & Ma trận Chuyên khoa | **14** nhóm triệu chứng phổ biến | `data/processed/triage/` |
| **Tầng 5** | Quy tắc Cờ đỏ Cấp cứu 115 kèm Negation Guardrail | **10** nhóm cấp cứu (Pass **30/30** Safety Test) | `data/processed/guardrails/` |

---

## 4. Mô hình AI & Kết quả Fine-tune

### Ngăn xếp Mô hình
- **Embedding Retriever:**
  - Baseline: `intfloat/multilingual-e5-base` (`vectorstore/e5_base/`)
  - Fine-tuned (Mặc định): `models/embeddings/e5_base_finetuned/` (`vectorstore/e5_base_finetuned/`)
  - Candidate: `BAAI/bge-m3` (`vectorstore/bge_m3/`) & Notebook Fine-tune `bge_m3_finetuned`
- **Cross-Encoder Reranker:** `BAAI/bge-reranker-v2-m3`
- **LLM Generator:** `Qwen/Qwen2.5-3B-Instruct` (Local Ollama `qwen2.5:3b` hoặc bản Fine-tune QLoRA `healthtriage-qwen3b`)

### Kết quả Fine-tune Embedding (`e5-base` → `e5_base_finetuned`)
Huấn luyện trên **3.740 Train / 420 Val triplets** (`1 Query + 1 Positive + 3 BM25 Hard Negatives`, **0% data leakage** với bộ benchmark `data/benchmark/model.json`). Kết quả lưu tại `models/embeddings/e5_base_finetuned/finetune_metrics_summary.json`:

| Chỉ số (Cosine IR — 420 ca Val) | Bản Base (`e5-base` gốc) | Bản Fine-tuned (`e5_base_finetuned`) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Recall@1 (Accuracy@1)** | 30.24% | **40.95%** | **+10.71%** |
| **Recall@3 (Top-3 RAG)** | 51.90% | **71.90%** | **+20.00%** |
| **Recall@5** | 60.48% | **75.48%** | **+15.00%** |
| **Recall@10** | 64.52% | **79.29%** | **+14.77%** |
| **MRR@10** | 0.4226 | **0.5635** | **+0.1409** |
| **NDCG@10** | 0.4773 | **0.6209** | **+0.1436** |
| **MAP@100** | 0.4293 | **0.5690** | **+0.1397** |

> **Giải thích nhanh:** Hệ thống lấy **Top-3** đoạn tài liệu cho LLM đọc nên **Recall@3 (+20%)** cho thấy tỉ lệ tìm trúng phác đồ tăng mạnh; **MRR@10** và **NDCG@10** tăng chứng tỏ tài liệu đúng được đẩy lên các vị trí đầu tiên (#1–#2) cao hơn hẳn bản gốc.

---

## 5. Giao diện Web Người dùng & Cổng Quản trị Admin

### A. Giao diện Người dùng (`http://127.0.0.1:8000/`)
- **Hồ sơ Sức khỏe Tùy chọn:** Cho phép điền nhanh Họ tên, Tuổi, Giới tính, Thai kỳ/Cho con bú, Bệnh nền/Dị ứng — hoặc bấm **`Bỏ qua (hỏi ngay)`** nếu đang vội.
- **💬 Trợ lý Y tế (Chat RAG):** Streaming từng chữ, render Markdown chuẩn, nút Sao chép / Phản hồi `👍 Hữu ích` – `👎 Chưa tốt`, nút tạo hội thoại mới, chip nguồn bấm mở `SourceDrawer` kèm nút **`📄 Mở PDF gốc`** tới đúng trang tài liệu Bộ Y tế.
- **🩺 Kiểm tra Triệu chứng (Triage OPQRST):** 14 thẻ triệu chứng trực quan có icon, thanh tiến trình 6 bước + nút chọn nhanh, xuất phân tầng nguy cơ & chuyển trực tiếp sang Trợ lý Y tế.
- **🚨 Cấp cứu 115:** Danh sách 10 nhóm dấu hiệu nguy hiểm kèm hướng dẫn hành động khẩn cấp.
- **💊 Tra cứu Thuốc (Dược thư):** Bộ lọc `Tất cả / OTC / ETC`, hỗ trợ tìm theo **biệt dược phổ biến tại Việt Nam** (`Panadol`, `Hapacol`, `Efferalgan`, `Augmentin`, `Smecta`, `Gaviscon`, `Clarityne`...), hiển thị đầy đủ không cắt chữ trong Modal chi tiết (ẩn liều đối với thuốc kê đơn ETC).

### B. Cổng Quản trị Admin Tách biệt (`http://127.0.0.1:8000/admin`)
Bảo vệ bằng mật khẩu quản trị (`ADMIN_PASSCODE` trong `.env`), gồm 4 phân hệ:
1. **📊 Tổng quan & Đánh giá:** Số liệu live (Người dùng, Lượt chat, Ca cấp cứu 115, Tỉ lệ 👍/👎), bảng so sánh Base vs. Fine-tuned và bộ 20 ca Golden Set.
2. **💬 Lịch sử Trò chuyện:** Tìm kiếm & lọc theo luồng xử lý / phản hồi `👎 Chưa tốt`; bấm từng dòng xem toàn bộ hội thoại, hồ sơ người hỏi và nguồn trích xuất.
3. **👥 Quản lý Người dùng:** Xem hồ sơ sức khỏe, số lượt hỏi và lọc lịch sử riêng theo từng người dùng.
4. **📚 Quản lý Kho Tài liệu Y tế:** Sửa tên hiển thị / chuyên khoa đồng bộ cho 64+ tài liệu; **Thêm văn bản y tế** hoặc **Tải lên file PDF mới** để tự động chunk, mã hóa và **nạp nóng trực tiếp vào FAISS (`Incremental Indexing`)** trong vài giây.

---

## 6. Cấu trúc Thư mục Dự án

```text
HealthTriage-AI/
├── app/
│   ├── main.py                      # FastAPI Server (Web UI, SSE Streaming, PDF Viewer, Admin CRUD APIs)
│   ├── storage.py                   # Lưu trữ SQLite cục bộ (data/app_state.db: bảng users & chat_logs)
│   └── static/
│       ├── index.html               # Giao diện Người dùng (/)
│       ├── app.js                   # Logic Chat Streaming, Profile Modal, Triage, Drug Search
│       ├── admin.html               # Giao diện Cổng Quản trị (/admin)
│       ├── admin.js                 # Logic Dashboard, Chat Logs, Users & Knowledge Base CRUD
│       └── styles.css               # Design System (Light/Dark tokens, Be Vietnam Pro)
│
├── src/
│   ├── config.py                    # Cấu hình trung tâm & tự động nạp .env
│   ├── pipeline.py                  # HealthTriageRAGPipeline kết nối 5 tầng
│   ├── ingestion/
│   │   ├── loader.py                # Đọc PDF Bộ Y tế & lọc trang hành chính
│   │   ├── cleaner.py               # Giải mã TCVN3, PUA, Horn, sửa dấu Ò->Õ
│   │   └── chunker.py               # Phân đoạn lâm sàng & gắn cờ an toàn
│   ├── embeddings/
│   │   └── embedding.py             # Quản lý e5_base, e5_base_finetuned, bge_m3, bge_m3_finetuned
│   ├── database/
│   │   ├── vector_db.py             # LocalVectorStore (FAISS + BM25)
│   │   └── build_vectorstore.py     # Script build VectorStore cho từng model Embedding
│   ├── retrieval/
│   │   ├── query_processor.py       # Chuẩn hóa không dấu, Cờ đỏ 115, OTC/ETC, OPQRST, Auto-OTC Dược thư
│   │   ├── retriever.py             # Hybrid Search + Weighted RRF + Bộ lọc Ngữ cảnh Chuyên khoa
│   │   └── reranker.py              # Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
│   └── generation/
│       ├── prompt.py                # System Prompt chuẩn Bộ Y tế + Grounding Check
│       ├── generator.py             # Ollama Streaming, QLoRA PeftModel, Chống lặp câu & Lọc chữ Hán
│       └── build_sft_dataset.py     # Script sinh tập SFT 1.278 mẫu ChatML cho Qwen2.5-3B QLoRA
│
├── training/
│   ├── colab_qlora_qwen25_3b.ipynb  # Notebook Colab train QLoRA Qwen2.5-3B -> xuất GGUF cho Ollama
│   └── colab_finetune_bge_m3.ipynb  # Notebook Colab Pro fine-tune BAAI/bge-m3 trên 3.740 triplets
│
├── evaluation/                      # Đánh giá Retrieval, Generation & 30 ca Safety Benchmark
├── tests/                           # Unit tests tự động (8/8 PASS)
├── data/                            # Dữ liệu 5 tầng, SFT dataset, benchmark & SQLite (app_state.db)
├── vectorstore/                     # Chỉ mục FAISS + BM25 cục bộ (e5_base, e5_base_finetuned, bge_m3)
├── models/                          # Trọng số đã fine-tune (models/embeddings/e5_base_finetuned)
├── main.py                          # Entry point CLI/Web của hệ thống
├── requirements.txt                 # Thư viện Python
└── .env                             # Cấu hình model đang hoạt động & mã Admin
```

---

## 7. Hướng dẫn Cài đặt & Chạy Nhanh (Windows / PowerShell)

### Bước 1: Cài môi trường Python & Ollama
```powershell
# Tạo và kích hoạt virtualenv (nếu chưa có)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Kéo mô hình Qwen2.5:3B cục bộ bằng Ollama
ollama pull qwen2.5:3b
```

### Bước 1b: Chuẩn bị Model & Chỉ mục (không có sẵn trong GitHub)
Các thư mục nặng sau bị `.gitignore` loại trừ (GitHub giới hạn 100 MB/file), cần tải hoặc tự build lại sau khi clone:

| Thư mục | Dung lượng | Cách có được |
| :--- | ---: | :--- |
| `models/embeddings/e5_base_finetuned/` | ~1,1 GB | Tải từ nơi lưu trữ của nhóm (Google Drive / Hugging Face Hub) hoặc fine-tune lại |
| `models/llm/HealthTriage_Qwen3B_QLoRA/gguf/` | ~1,8 GB | Chạy `training/colab_qlora_qwen25_3b.ipynb` trên Colab, rồi `ollama create healthtriage-qwen3b -f Modelfile` |
| `vectorstore/<model_key>/` | ~140 MB/bộ | `.\.venv\Scripts\python.exe src\database\build_vectorstore.py --model-key e5_base_finetuned` |
| `data/raw/` | ~260 MB | PDF gốc Bộ Y tế & Dược thư (chỉ cần khi muốn chạy lại bước ingestion/chunking) |

> Dữ liệu đã xử lý sẵn (`data/chunks/`, `data/processed/`, `data/benchmark/`) **có trong repo**, nên chỉ cần model Embedding là build được chỉ mục và chạy web.

### Bước 2: Cấu hình file `.env`
Tạo `.env` từ `.env.example` (hoặc chỉnh trực tiếp):
```env
EMBEDDING_MODEL_KEY=e5_base_finetuned
LLM_OLLAMA_MODEL_NAME=qwen2.5:3b
LLM_OLLAMA_BASE_URL=http://localhost:11434
ADMIN_PASSCODE=admin123
```

### Bước 3: Khởi động hệ thống
```powershell
# Chạy Web UI (Người dùng tại http://127.0.0.1:8000 | Admin tại http://127.0.0.1:8000/admin)
.\.venv\Scripts\python.exe main.py --mode web

# Chạy toàn bộ Unit Tests (8/8)
.\.venv\Scripts\python.exe main.py --mode test

# Hỏi nhanh 1 câu từ Terminal
.\.venv\Scripts\python.exe main.py --mode query --query "Chống chỉ định của Metformin theo mức lọc cầu thận eGFR là gì?"

# Chạy đánh giá đối chứng giữa bản gốc và bản fine-tune trên 20 ca Golden Set
.\.venv\Scripts\python.exe main.py --mode evaluate --model-key e5_base
.\.venv\Scripts\python.exe main.py --mode evaluate --model-key e5_base_finetuned
```

---

## 8. Quy trình Fine-tune Đầy đủ (Embedding + LLM QLoRA)

### A. Fine-tune LLM `Qwen2.5-3B-Instruct` bằng QLoRA (trên Google Colab T4/Pro)
1. Sinh lại tập SFT (nếu có cập nhật dữ liệu):
   ```powershell
   .\.venv\Scripts\python.exe src\generation\build_sft_dataset.py
   ```
   Tạo ra `data/processed/finetune_llm/train_sft.jsonl` (**1.278 mẫu**) và `val_sft.jsonl` (**144 mẫu**).
2. Mở `training/colab_qlora_qwen25_3b.ipynb` trên Google Colab (chọn GPU), tải 2 file `.jsonl` lên và chạy toàn bộ để xuất thư mục GGUF (`unsloth.Q4_K_M.gguf` + `Modelfile`).
3. Nạp model đã fine-tune vào Ollama trên máy local:
   ```powershell
   ollama create healthtriage-qwen3b -f Modelfile
   ```
4. Đổi 1 dòng trong `.env`: `LLM_OLLAMA_MODEL_NAME=healthtriage-qwen3b` và khởi động lại web.

### B. Fine-tune Embedding Candidate `BAAI/bge-m3` (trên Google Colab Pro)
1. Mở `training/colab_finetune_bge_m3.ipynb` trên Colab Pro GPU, tải `train_triplets.jsonl` và `val_triplets.jsonl` từ `data/processed/finetune_embedding/` lên và chạy (~15 phút).
2. Tải thư mục `bge_m3_finetuned` về đặt tại `models/embeddings/bge_m3_finetuned/` rồi build VectorStore:
   ```powershell
   .\.venv\Scripts\python.exe src\database\build_vectorstore.py --model-key bge_m3_finetuned
   ```
3. Chuyển sang dùng bằng cách đặt `EMBEDDING_MODEL_KEY=bge_m3_finetuned` trong `.env`.

---

## 9. Đóng gói & Mở rộng Tương lai (Future Work)
- **Di chuyển Cơ sở dữ liệu:** Tầng lưu trữ người dùng & hội thoại được cô lập hoàn toàn trong `app/storage.py` (hiện dùng SQLite `data/app_state.db`), có thể chuyển sang PostgreSQL / Cloud DB mà không ảnh hưởng pipeline RAG.
- **Vòng lặp cải tiến liên tục (RLHF / SFT Loop):** Xuất các câu trả lời bị người dùng đánh giá `👎 Chưa tốt` từ trang `/admin`, hiệu đính bởi chuyên môn y tế và nạp lại vào `train_sft.jsonl` để tái huấn luyện LoRA.
