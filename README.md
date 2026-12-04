# HealthTriage AI — Hệ thống RAG Y khoa 5 Tầng & Phân loại Triệu chứng An toàn (Tiếng Việt)

> **Lưu ý an toàn y khoa:** HealthTriage AI là công cụ hỗ trợ cung cấp thông tin sức khỏe ban đầu dựa trên tài liệu chính thống của Bộ Y tế và Dược thư Quốc gia Việt Nam. Ứng dụng **không chẩn đoán bệnh, không kê đơn thuốc** và **không thay thế thăm khám của bác sĩ / dược sĩ**.

---

## 1. Giới thiệu Tổng quan

**HealthTriage AI** (`healthtriage-vn`) là hệ thống **Closed-domain Medical RAG** chạy cục bộ (local-first, tối ưu cho laptop 16 GB RAM CPU-only với Ollama), được **Full Fine-tune** ở cả hai tầng **Embedding Retriever** và **LLM Generator** nhằm giải quyết 3 bài toán cốt lõi trong tư vấn sức khỏe tiếng Việt:

1. **An toàn cấp cứu tuyệt đối (0ms):** Tự động phát hiện 10 nhóm dấu hiệu **Cờ đỏ 115** (đau thắt ngực/ACS, đột quỵ FAST, suy hô hấp, phản vệ, xuất huyết nặng, co giật...) kèm bộ lọc phủ định (*negation guardrail*), bỏ qua LLM để cảnh báo gọi 115 ngay lập tức (đạt **30/30 — 100%** Safety Benchmark).
2. **Chốt chặn thuốc Kê đơn (ETC) & Không kê đơn (OTC):** Đối chiếu trực tiếp với **Danh mục OTC Cục Quản lý Dược (5.232 thuốc)** và **Dược thư Quốc gia Việt Nam (684 chuyên luận)** — khóa tuyệt đối việc tự ý khuyên mua hoặc chia liều thuốc kê đơn (ETC), đồng thời cung cấp liều chuẩn & chống chỉ định cho thuốc OTC hợp lệ.
3. **Truy hồi chính xác & Trích nguồn kiểm chứng được:** Kết hợp **Hybrid Search (`FAISS Dense + BM25 Sparse → Weighted RRF`)**, **Embedding đã Fine-tune (`bge_m3_finetuned` / `e5_base_finetuned`)**, **Bộ lọc ngữ cảnh chuyên khoa** (chặn tài liệu Sản phụ khoa / Nhi khoa / Tâm thần / Da liễu lạc đề) và **mở thẳng file PDF gốc của Bộ Y tế tới đúng số trang**.

---

## 2. Kiến trúc Luồng Xử lý 5 Tầng

```text
Người dùng đặt câu hỏi (Tiếng Việt có dấu / không dấu) + Hồ sơ tùy chọn (Tuổi, Giới tính, Bệnh nền)
        │
        ▼
[1] Tiền xử lý & Guardrails (src/retrieval/query_processor.py)
    ├── Chuẩn hóa tiếng Việt không dấu (không bịa thêm triệu chứng)
    ├── Tầng 5: Quét Cờ đỏ Cấp cứu 115 + Negation Guard ──► NẾU NGUY HIỂM ──► Cảnh báo 115 (0ms)
    ├── Chốt chặn Ngoài phạm vi (Trend / Dịch mới thời gian thực) ──► Trả lời trung thực (0ms, không gắn nguồn ảo)
    └── Tầng 1–2 & 4: Nhận diện thuốc OTC/ETC + Kịch bản OPQRST + Tự động nạp Dược thư OTC cho triệu chứng
        │
        ▼
[2] Truy hồi Lai — Hybrid Retrieval (src/retrieval/retriever.py)
    ├── FAISS Dense (bge_m3_finetuned / e5_base_finetuned) + BM25 Sparse (Unigram/Bigram y khoa)
    ├── Weighted RRF + Bộ lọc Ngữ cảnh Chuyên khoa (chống rò liều Nhi khoa / Hậu sản / Da liễu)
    └── (Tùy chọn) Cross-Encoder Reranker (BAAI/bge-reranker-v2-m3)
        │
        ▼
[3] Sinh câu trả lời An toàn — Grounded Generation (src/generation/prompt.py + generator.py)
    ├── LLM Qwen2.5-3B-Instruct QLoRA (Ollama: healthtriage-qwen3b, num_ctx=4096)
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
| **Tầng 5** | Quy tắc Cờ đỏ Cấp cứu 115 kèm Negation Guardrail | **10** nhóm cấp cứu (**30/30** Safety Test) | `data/processed/guardrails/` |

---

## 4. Kết quả Fine-tune (Embedding & LLM QLoRA)

### A. So sánh Embedding trước & sau Fine-tune (420 ca Validation, 0% data leakage)
Huấn luyện trên **3.740 Train / 420 Val triplets** (`1 Query + 1 Positive + 3 BM25 Hard Negatives`):

| Chỉ số (Cosine IR) | `e5-base` gốc | `e5_base_finetuned` | `bge-m3` gốc | **`bge_m3_finetuned`** |
| :--- | :---: | :---: | :---: | :---: |
| **Recall@1 (Accuracy@1)** | 30.24% | 40.95% (+10.71%) | 30.24% | **44.52%** (+14.29%) |
| **Recall@3 (Top-3 RAG)** | 51.90% | 71.90% (+20.00%) | 55.71% | **73.81%** (+18.10%) |
| **Recall@5** | 60.48% | 75.48% (+15.00%) | 62.38% | **78.81%** (+16.43%) |
| **Recall@10** | 64.52% | 79.29% (+14.77%) | 67.14% | **83.10%** (+15.95%) |
| **MRR@10** | 0.4226 | 0.5635 (+0.1409) | 0.4394 | **0.5950** (+0.1556) |
| **NDCG@10** | 0.4773 | 0.6209 (+0.1436) | 0.4967 | **0.6536** (+0.1569) |

### B. Fine-tune LLM (`Qwen2.5-3B-Instruct` QLoRA → `healthtriage-qwen3b`)
- **Dữ liệu SFT:** **1.278 mẫu Train / 144 mẫu Val** (`data/processed/finetune_llm/`) phủ 5 kỹ năng: Grounded RAG có nhiễu, Tư vấn OTC chuẩn Dược thư, Chặn thuốc ETC, Hỏi bệnh OPQRST, Từ chối ngoài phạm vi.
- **Cấu hình:** Unsloth 4-bit QLoRA (`r=16`, `lora_alpha=32`, 2 epochs, `Validation Loss = 0.4538`), xuất **GGUF `Q4_K_M` (~1.84 GB)** nạp vào Ollama (`TEMPLATE` ChatML chuẩn Qwen2.5, `num_ctx 4096`).

---

## 5. Giao diện Web Người dùng & Cổng Quản trị Admin

- **Trang Người dùng (`http://127.0.0.1:8000/`):**
  - **Hồ sơ Sức khỏe Tùy chọn:** Điền nhanh Tên, Tuổi, Giới tính, Thai kỳ, Bệnh nền (hoặc bấm `Bỏ qua`); tự làm mới thành người dùng mới khi khởi động lại server hoặc bấm `🔄 Người dùng mới`.
  - **💬 Trợ lý Y tế:** SSE Streaming từng chữ, render Markdown chuẩn, nút Sao chép / Phản hồi `👍/👎`, chip nguồn chỉ hiển thị sau khi trả lời xong kèm nút **`📄 Mở PDF gốc`** tới đúng trang tài liệu Bộ Y tế.
  - **🩺 Kiểm tra Triệu chứng (OPQRST):** 14 thẻ triệu chứng có icon, thanh tiến trình 6 bước + nút chọn nhanh, xuất phân tầng nguy cơ & chuyển sang Trợ lý Y tế.
  - **🚨 Cấp cứu 115** & **💊 Tra cứu Thuốc:** Lọc `Tất cả / OTC / ETC`, hỗ trợ tìm theo biệt dược (`Panadol`, `Hapacol`, `Efferalgan`, `Augmentin`, `Smecta`...), xem đầy đủ không cắt chữ.
- **Cổng Quản trị Admin (`http://127.0.0.1:8000/admin`):**
  - Bảo vệ bằng mật khẩu (`ADMIN_PASSCODE` trong `.env`), gồm 4 tab: **Tổng quan & Metrics**, **Lịch sử Chat**, **Quản lý Người dùng**, và **Quản lý Tài liệu Y tế** (sửa tên/chuyên khoa, thêm văn bản hoặc tải lên PDF mới nạp nóng trực tiếp vào FAISS).

---

## 6. Cấu trúc Thư mục Dự án

```text
healthtriage-vn/
├── app/
│   ├── main.py                              # FastAPI Server (Web UI, SSE Streaming, PDF Viewer, Admin CRUD)
│   ├── storage.py                           # SQLite cục bộ (data/app_state.db: users & chat_logs)
│   └── static/                              # index.html, app.js, admin.html, admin.js, styles.css
│
├── src/
│   ├── config.py                            # Cấu hình trung tâm & tự động nạp .env
│   ├── pipeline.py                          # HealthTriageRAGPipeline kết nối 5 tầng
│   ├── ingestion/                           # loader.py, cleaner.py, chunker.py
│   ├── embeddings/embedding.py              # Quản lý e5_base, e5_base_finetuned, bge_m3, bge_m3_finetuned
│   ├── database/
│   │   ├── vector_db.py                     # LocalVectorStore (FAISS + BM25)
│   │   ├── build_vectorstore.py             # Build VectorStore cho từng model Embedding
│   │   └── shrink_safetensors_fp16.py       # Chia shard FP16 tránh lỗi Windows paging file (os error 1455)
│   ├── retrieval/                           # query_processor.py, retriever.py, reranker.py
│   └── generation/                          # prompt.py, generator.py, build_sft_dataset.py
│
├── training/
│   ├── colab_qlora_qwen25_3b.ipynb          # Train QLoRA Qwen2.5-3B -> GGUF Q4_K_M + lưu Google Drive
│   ├── colab_finetune_bge_m3.ipynb          # Fine-tune BAAI/bge-m3 trên Colab Pro GPU
│   └── colab_build_bge_m3_vectorstore.ipynb # Encode 18.394 chunks thành faiss_index.bin trên Colab GPU
│
├── evaluation/                              # test_retrieval.py, test_generation.py, evaluate_rag.py
├── tests/                                   # Unit tests tự động (8/8 PASS)
├── data/                                    # Dữ liệu 5 tầng, SFT dataset & benchmark model.json
├── vectorstore/                             # Chỉ mục FAISS + BM25 cục bộ (không commit lên GitHub)
├── models/                                  # Trọng số fine-tune (không commit lên GitHub)
├── main.py                                  # Entry point CLI/Web
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 7. Hướng dẫn Cài đặt & Chạy Nhanh (Windows / PowerShell)

### Bước 1: Cài môi trường Python & Ollama
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

### Bước 2: Chuẩn bị Model & Chỉ mục *(sau khi clone từ GitHub)*
Vì GitHub giới hạn 100 MB/file, `models/`, `vectorstore/` và `data/raw/` không có sẵn trong repo:
1. **Embedding (`bge_m3_finetuned` hoặc `e5_base_finetuned`):** Tải trọng số về đặt trong `models/embeddings/<model_key>/`, hoặc dùng trực tiếp `e5_base` / `bge_m3` gốc. *(Nếu `model.safetensors` > 2 GB gặp lỗi Windows `os error 1455`, chạy `.\.venv\Scripts\python.exe src\database\shrink_safetensors_fp16.py` để chuyển sang FP16 sharded).*
2. **Build chỉ mục VectorStore:**
   ```powershell
   .\.venv\Scripts\python.exe src\database\build_vectorstore.py --model-key e5_base_finetuned
   ```
   *(Với `bge_m3_finetuned`, khuyên dùng `training/colab_build_bge_m3_vectorstore.ipynb` trên Colab GPU ~1.5 phút).*
3. **LLM QLoRA (`healthtriage-qwen3b`):** Tải thư mục `gguf/` (hoặc train bằng `training/colab_qlora_qwen25_3b.ipynb`) và nạp vào Ollama:
   ```powershell
   cd "models\llm\HealthTriage_Qwen3B_QLoRA\gguf"
   ollama create healthtriage-qwen3b -f Modelfile
   cd "..\..\..\.."
   ```

### Bước 3: Cấu hình `.env`
Copy `.env.example` thành `.env`:
```env
EMBEDDING_MODEL_KEY=bge_m3_finetuned
LLM_OLLAMA_MODEL_NAME=healthtriage-qwen3b
LLM_OLLAMA_BASE_URL=http://localhost:11434
ADMIN_PASSCODE=mat-khau-quan-tri-cua-ban
```

### Bước 4: Khởi chạy & Kiểm thử
```powershell
# Chạy Web UI (Người dùng: http://127.0.0.1:8000 | Admin: http://127.0.0.1:8000/admin)
.\.venv\Scripts\python.exe main.py --mode web

# Chạy Unit Tests (8/8)
.\.venv\Scripts\python.exe main.py --mode test

# Đánh giá Benchmark 30 ca Safety + 20 ca Retrieval + Generation
.\.venv\Scripts\python.exe main.py --mode evaluate --model-key bge_m3_finetuned

# Hỏi nhanh 1 câu từ Terminal
.\.venv\Scripts\python.exe main.py --mode query --query "Đau đầu nhẹ do căng thẳng có thể tham khảo thuốc không kê đơn nào?"
```
