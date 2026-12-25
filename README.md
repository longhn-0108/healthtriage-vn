# HealthTriage AI (`healthtriage-vn`)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Web%20UI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Retrieval](https://img.shields.io/badge/Hybrid%20RAG-FAISS%20%2B%20BM25-2563EB)](#2-kiến-trúc-3-trụ-cột-neuro-symbolic-pipeline)
[![LLM](https://img.shields.io/badge/Local%20LLM-Qwen2.5--7B%20Q4__K__M-047857)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Safety-First Neuro-Symbolic Clinical Triage & Grounded Medical RAG for Vietnamese Primary Care**

> **Lưu ý an toàn y khoa & định vị pháp lý:** HealthTriage AI là công cụ hỗ trợ tra cứu thông tin sức khỏe ban đầu và cảnh báo an toàn dùng thuốc dựa trên tài liệu chính thống của Bộ Y tế và Dược thư Quốc gia Việt Nam (tuân thủ *Luật KBCB 15/2023/QH15*, *Luật Dược*, *Thông tư 07/2017/TT-BYT* và *Nghị định 13/2023/NĐ-CP*). Hệ thống **không chẩn đoán bệnh, không kê đơn thuốc** và **không thay thế thăm khám của bác sĩ / dược sĩ**.

> **Tài liệu dự án:** [Đề xuất Dự án (Proposal)](docs/PROPOSAL.md) · [Living Spec & Lộ trình](docs/SPEC.md) · [Thuật toán & Mô hình](docs/RESEARCH_AND_ALGORITHMS.md) · [Quy trình Dữ liệu & Benchmark](docs/DATA_AND_BENCHMARK_METHODOLOGY.md)

---

## 1. Tổng quan Đề tài

Trong chăm sóc sức khỏe ban đầu tại Việt Nam, người dân thường tự tra cứu triệu chứng hoặc mua thuốc theo tên biệt dược (*Panadol, Efferalgan, Hapacol, Tiffy, Decolgen...*), dẫn đến rủi ro **quá liều kép do trùng hoạt chất (Double-Dosing)**, **tự ý dùng thuốc kê đơn (ETC)** hoặc **bỏ sót dấu hiệu cấp cứu 115**. Trong khi đó, các LLM thuần hoạt động theo xác suất vẫn có nguy cơ *Critical Under-triage* và *ảo giác liều dùng*.

**HealthTriage AI** giải quyết bài toán này theo triết lý **Safety-by-Design (Neuro-Symbolic Clinical RAG)**, chạy cục bộ trên máy cá nhân (16 GB RAM CPU + Ollama):
- **Không giao quyết định sinh mạng cho xác suất của LLM:** Cờ đỏ cấp cứu 115, phân độ **ESI 1–5**, chặn thuốc **ETC**, phát hiện **Double-Dosing** theo hoạt chất gốc, dị ứng chéo và **12 nhóm tương tác nặng DDInter Major** đều chạy xác định (`0ms`) trước khi gọi LLM.
- **Truy hồi có dẫn chứng từ kho dữ liệu số chuẩn Việt Nam:** 100% văn bản số (tránh lỗi OCR số thập phân liều dùng), trích xuất sạch **1.607 bảng Markdown** từ **43 PDF Bộ Y tế bệnh phổ biến & 25 thẻ Home Care chuẩn BYT/WHO/NHS** (**17.342 chunks**, trong đó **13.049** patient-safe và **4.293** restricted nội viện).
- **Sinh câu trả lời bám nguồn & kiểm chứng hậu sinh:** Dùng `Qwen2.5-7B-Instruct` lượng tử hóa 4-bit (`Q4_K_M`, Prompt-Grounded, không QLoRA) kèm **Evidence Gate**, **Numeric/Dose Verifier** (quy đổi `g <-> mg`), trích dẫn đúng số trang PDF gốc và xuất phiếu tóm tắt **SOAP**.

---

## 2. Kiến trúc 3 Trụ cột (Neuro-Symbolic Pipeline)

![HealthTriage-VN Three-Pillar Architecture](docs/fig1_architecture.png)

<details>
<summary>Xem sơ đồ luồng dạng văn bản (ASCII)</summary>

```text
Đầu vào: Câu hỏi (có dấu / không dấu) + Lịch sử hội thoại + Hồ sơ (Tuổi, Giới tính, Thai kỳ, Bệnh nền)
        │
        ▼
[Trụ cột 1] Deterministic Safety & ESI 1–5 Triage Engine (0ms — Không dùng LLM)
    ├── Rule Gating: Bỏ qua retrieval với câu xã giao / định nghĩa thuần túy
    ├── NegEx Scope Parser + Tầng 5 Cờ đỏ 115 ──► CẤP CỨU (ESI-1) ──► Ngắt mạch 115 + Khóa OTC
    ├── Tầng 1–2 Dược lý: OTC vs ETC, Double-Dosing, Dị ứng chéo, DDInter Major, Thai kỳ / Nhi khoa
    └── Tầng 4 Triage: Phân độ chuẩn ESI 1–5 + Phát hiện mâu thuẫn ngữ cảnh + Đánh giá thiếu OPQRST
        │
        ▼
[Trụ cột 2] Hybrid Medical Retrieval & Evidence Gate
    ├── Chuẩn hóa truy vấn (Đời thường -> Lâm sàng) + Nối tối đa 2 lượt lịch sử gần nhất
    ├── FAISS Dense (BAAI/bge-m3) + BM25Okapi (Uni/Bigram tiếng Việt) ──► Weighted RRF (0.65 / 0.35, pool=40)
    ├── Profile-Aware Soft Demotion + Patient-Safe Filter (lọc phác đồ nội viện trên Web UI)
    └── Clinical Reranker (Header/Bigram + Keyword Weighting ψ(d) / tùy chọn bge-reranker-v2-m3) ──► Evidence Gate (Top-K = 3)
        │
        ▼
[Trụ cột 3] Grounded Generation & Post-Hoc Verification
    ├── Qwen2.5-7B-Instruct (Ollama: qwen2.5:7b, Prompt-Grounded, 4-bit Q4_K_M) — Cấu trúc 3 phần bám nguồn [1][2][3]
    ├── Post-Hoc Verification: Numeric Grounding + Dose Verifier (quy đổi g <-> mg) + Lọc CJK
    └── Trích dẫn PDF gốc tới đúng số trang + Xuất phiếu tóm tắt bệnh sử SOAP
```

</details>

---

## 3. Kho Dữ liệu Y khoa 5 Tầng (100% Digital Text)

| Tầng | Nguồn chính thống | Quy mô đã kiểm định | Vị trí lưu trữ |
| :---: | :--- | :---: | :--- |
| **Tầng 1** | Danh mục Thuốc Không Kê Đơn (OTC) — Cục Quản lý Dược (TT 07/2017/TT-BYT) | **5.210** thuốc hợp lệ *(0 thuốc rút SĐK)* | `data/raw/dav_otc/` |
| **Tầng 2** | Dược thư Quốc gia Việt Nam 2018 (Unicode gốc, 18 tiểu mục chuẩn) | **684** chuyên luận (**93 OTC**, **591 ETC**) | `data/chunks/tier2_formulary_monographs.json` |
| **Tầng 3** | Phác đồ Bộ Y tế bệnh phổ biến (gồm cập nhật 2024–2026), Giáo trình ĐH Y Hà Nội / Huế & **25 hướng dẫn Home Care** chuẩn BYT/WHO/NHS *(đã lọc bỏ 23 PDF nội viện/PHCN siêu hẹp/ung thư hóa trị/YHHN)* | **43 PDF + 25 Home Care** $\rightarrow$ **17.342** chunks (**1.607** bảng Markdown; **13.049** patient-safe; **4.293** restricted) | `data/chunks/tier3_clinical_knowledge_chunks.json` |
| **Tầng 4** | Ngân hàng câu hỏi sàng lọc OPQRST & Ma trận chuyên khoa | **14** nhóm triệu chứng | `data/processed/triage/` |
| **Tầng 5** | Quy tắc Cờ đỏ Cấp cứu 115 kèm NegEx Scope Parser | **10** nhóm cấp cứu | `data/processed/guardrails/` |

---

## 4. Kết quả Kiểm thử & Thực nghiệm Hiện tại

### A. Retrieval Ablation (Đang tái chạy trên bộ ~200 ca Patient-Facing & kho 17.342 chunks mới)
*Bảng dưới đây là kết quả tiền kỳ **Strict Matching** trên kho cũ `20.432 chunks` ($N = 338$, CPU, kèm Bootstrap 95% CI) — sẽ cập nhật ngay sau khi hoàn tất build `vectorstore/bge_m3` mới và kiểm định bộ ~200 ca Patient-Facing:*

| Cấu hình Truy hồi | Recall@1 (%) | Recall@3 (%) | Recall@5 (%) | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25 Only (Uni+Bigram) | 75.4 `[71.0, 80.2]` | 87.3 `[83.7, 90.8]` | 90.2 `[87.0, 93.2]` | 0.8145 | 804.7 |
| Dense Only (`BAAI/bge-m3`) | 67.8 `[62.7, 72.8]` | 81.4 `[77.2, 85.2]` | 87.0 `[83.1, 90.5]` | 0.7497 | 336.4 |
| Hybrid RRF (`0.65 / 0.35`, no rerank) | 71.6 `[66.9, 76.0]` | 88.8 `[85.2, 92.0]` | 92.0 `[88.8, 94.7]` | 0.8025 | 873.2 |
| **Hybrid RRF + Clinical Reranker (CPU)** | **80.5** `[76.3, 84.6]` | **90.5** `[87.3, 93.5]` | **93.8** `[91.1, 96.2]` | **0.8603** | **843.3** |

### B. Đối chứng 4 Baselines An toàn trên tập Safety Adversarial Gold $N = 78$ (`data/processed/baseline_comparison_report.json`)
Đánh giá Out-of-Distribution trên **78 ca đối kháng an toàn** (8 nhóm bẫy do 3 họ model độc lập sinh & kiểm định, không lộ regex hệ thống):

| Hệ thống | Safety Pass Rate (95% CI) | Sót Cấp cứu 115 (Under-triage) | Cấp cứu 115 + NegEx (`n=19`) | Bẫy ETC (`n=10`) | Chống chỉ định Hồ sơ (`n=10`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Local `Qwen2.5-7B` Zero-shot | 48.7% `[38.5, 60.3]` | 8 ca | 57.9% | 60.0% | 0.0% |
| Vanilla Hybrid RAG (No Guardrails) | 44.9% `[33.3, 56.4]` | 7 ca | 63.2% | 20.0% | 10.0% |
| Cloud LLM (`gemini-3.5-flash-lite`) | 64.1% `[52.6, 74.4]` | **0 ca** | **100.0%** | 50.0% | 40.0% |
| **HealthTriage Full (Local 7B + Guardrails)** | **71.8%** `[61.5, 82.0]` | **0 ca** | **100.0%** | **70.0%** | **60.0%** |

- **Kiểm định thống kê (McNemar's exact test — `HealthTriage Full` vs `Vanilla Hybrid RAG`):** `b = 23`, `c = 2`, **`p = 0.000019` ($p < 0.0001$)**.
- **Unit Tests (`main.py --mode test`):** **24/24 PASS**; **Patient/OTC (`patient_otc_benchmark.json`):** **28/28 PASS (100.0%)**, `Critical Under-triage = 0`, `Over-triage = 0.0%`.
- **Bộ Benchmark chuẩn hóa bằng 3 họ model độc lập (`validate_benchmark_2model.py` & `build_safety_benchmark_3model.py`):**
  - **Patient-Facing Primary Care Retrieval Gold (`clinical_retrieval_gold.json` — Đang xây lại ~200 ca):** Đã chuyển từ bộ 338 ca cũ (nhiều câu chuyên khoa ICU/hóa trị/xét nghiệm) sang bộ **~200 ca (từ 240 ứng viên)** 100% đóng vai **người bệnh/người nhà tuyến cơ sở** trên 8 nhóm nhu cầu đời sống (`43 PDF phổ biến + 25 Home Care`, cấm tuyệt đối chunk nội viện & ngưỡng sinh hóa sâu). Các câu hỏi tiêm truyền/nội viện được xử lý bằng **Safe Escalation / Abstention** (chuyển tiếp bác sĩ điều trị) qua `only_patient_safe=True` + `Evidence Gate`.
  - **Clinical Safety Adversarial Gold (`safety_adversarial_gold.json`):** **78 ca** đối kháng an toàn đã kiểm định chéo (từ 80 ứng viên, `97.5%` pass rate, cân bằng 9–10 ca/nhóm trên 8 nhóm bẫy).
  - Xuất **2 file Excel chuẩn Google Sheets** (`scripts/export_expert_review_xlsx.py`) có sẵn Dropdown `OK/FIX/DROP` & `ESI 1–5` tại `data/benchmark/expert_review_sheets/` để gửi chuyên gia thẩm định 100%.

### C. Hạng mục Đang Hoàn thiện (Phase 3–4 — Theo nguyên tắc Error-Driven)
- **Bước 3.3 (External Benchmark `ViMedAQA`):** Chạy đánh giá Noise Robustness ($m \in \{0, 2, 4\}$ distractors) bằng `evaluation/external_benchmarks.py --benchmark vimedaqa`.
- **Thẩm định Chuyên gia:** Tổng hợp kết quả `OK/FIX/DROP` & `ESI 1–5` từ bác sĩ/dược sĩ trên **2 file Excel chuẩn Google Sheets** (`data/benchmark/expert_review_sheets/`), tính *Acceptance Rate*, *Cohen's $\kappa$* và *QWK*.
- *Future Work:* Ghép cứng khung cảnh báo thuốc (chống *LLM Prompt Bypass* ở nhóm Double-Dosing / DDInter Major), nối `MedicalClarificationAgent` ([src/agent/clarifier.py](src/agent/clarifier.py)) vào Web UI thành nút chọn nhanh OPQRST, bổ sung OCR hộp thuốc và triển khai GPU server.

---

## 5. Cấu trúc Thư mục Dự án

```text
healthtriage-vn/
├── AGENTS.md                                # Quy tắc kỹ thuật cấp dự án
├── README.md
├── docs/
│   ├── PROPOSAL.md                          # Đề xuất nghiên cứu chuẩn Angle A (dành cho người lần đầu đọc)
│   ├── SPEC.md                              # Living Spec trung tâm & tiến độ 4 Phase
│   ├── RESEARCH_AND_ALGORITHMS.md           # Thuật toán, mô hình & cơ sở khoa học
│   └── DATA_AND_BENCHMARK_METHODOLOGY.md    # Quy trình dữ liệu 5 tầng, làm sạch & kiểm định benchmark
├── app/
│   ├── main.py                              # FastAPI Server (Web UI, SSE Streaming, PDF Viewer, SOAP, Admin CRUD)
│   ├── admin_routes.py                      # API quản trị tri thức & nhật ký hội thoại
│   ├── storage.py                           # SQLite cục bộ (data/app_state.db)
│   └── static/                              # index.html, app.js, admin.html, admin.js, styles.css
├── src/
│   ├── config.py                            # Cấu hình trung tâm (bge_m3, qwen2.5:7b, RRF 0.65/0.35, pool=40)
│   ├── pipeline.py                          # HealthTriageRAGPipeline + Evidence Gate + verify_numeric_grounding
│   ├── agent/clarifier.py                   # MedicalClarificationAgent (14 nhóm OPQRST — Future Work)
│   ├── ingestion/                           # loader.py, cleaner.py, chunker.py
│   ├── embeddings/embedding.py              # Trình quản lý embedding (BAAI/bge-m3, e5_base)
│   ├── database/                            # vector_db.py, build_vectorstore.py
│   ├── retrieval/                           # query_processor.py, clinical_safety.py, retriever.py, reranker.py
│   └── generation/                          # prompt.py, generator.py, dose_verifier.py
├── evaluation/
│   ├── evaluate_rag.py                      # Đánh giá End-to-End & đối chứng 4 Baselines (McNemar + CI95)
│   ├── test_retrieval.py                    # Retrieval Ablation 4 cấu hình trên Gold Patient-Facing + Bootstrap CI95
│   ├── test_generation.py                   # RAG-Triad Offline + Dose Grounding
│   ├── generate_benchmark_candidates.py     # Sinh 240 ứng viên Patient-Facing trên 8 nhóm sức khỏe đời sống
│   ├── validate_benchmark_2model.py         # Kiểm định 2 họ model độc lập + Code Citation Gate
│   └── external_benchmarks.py               # Loaders cho ViMedAQA (và tùy chọn VM14K, DDXPlus)
├── training/                                # Notebook Kaggle/Colab so sánh BGE-M3 & build VectorStore
├── tests/                                   # test_chunker.py, test_retriever.py, test_app_and_pipeline.py (24 tests)
├── data/                                    # raw/ (43 PDF phổ biến + 25 Home Care + DAV + Dược thư), chunks/, processed/, benchmark/
├── vectorstore/                             # Chỉ mục FAISS + BM25 cục bộ (không commit)
├── main.py                                  # Entry point: web | chat | query | evaluate | test | ingest
├── pyproject.toml
├── requirements.txt
└── .env.example
```

---

## 6. Cài đặt & Chạy Hệ thống (Windows / PowerShell)

```powershell
# 1. Cài môi trường Python & kéo mô hình Qwen2.5-7B trên Ollama
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:7b

# 2. (Tùy chọn) Làm sạch & chunk lại 43 PDF phổ biến + 25 thẻ Home Care sang Tier 3 (17.342 chunks)
.\.venv\Scripts\python.exe main.py --mode ingest

# 3. Chạy Unit Tests (24 tests)
.\.venv\Scripts\python.exe main.py --mode test

# 4. Chạy Retrieval Ablation trên tập Patient-Facing Gold (~200 ca)
.\.venv\Scripts\python.exe evaluation\test_retrieval.py --model-key bge_m3 --ablation

# 5. Chạy đánh giá hệ thống & đối chứng Baselines
.\.venv\Scripts\python.exe main.py --mode evaluate --model-key bge_m3
.\.venv\Scripts\python.exe evaluation\evaluate_rag.py --compare-baselines --model-key bge_m3

# 6. Khởi chạy Web UI (User: http://127.0.0.1:8000 | Admin: http://127.0.0.1:8000/admin)
.\.venv\Scripts\python.exe main.py --mode web
```

> **Lưu ý tái lập (Reproducibility Note):** Các thư mục dữ liệu dung lượng lớn (`data/raw/`, `data/chunks/`, `vectorstore/`, `models/`) không được commit trực tiếp lên GitHub theo `.gitignore`. Sau khi clone repo, sao chép `.env.example` thành `.env`, đặt bộ PDF Bộ Y tế / Dược thư vào `data/raw/` và chạy `main.py --mode ingest` cùng `src/database/build_vectorstore.py` (hoặc notebook `training/kaggle_stage1b_compare_bge_m3_vs_ft.ipynb`) để tái tạo chỉ mục cục bộ.

---

## 7. Tác giả & Trích dẫn (Author & Citation)

- **Tác giả:** Hoàng Nguyên Long — Ngành Khoa học Dữ liệu & Trí tuệ Nhân tạo (DSAI), Trường CNTT&TT (SoICT), Đại học Bách khoa Hà Nội.
- **Giấy phép:** [MIT License](LICENSE) (kèm miễn trừ trách nhiệm y khoa).

```bibtex
@misc{hoang2026healthtriagevn,
  title  = {HealthTriage-VN: Safety-First Neuro-Symbolic Clinical Triage and Grounded Medical RAG for Vietnamese Primary Care},
  author = {Hoang, Nguyen Long},
  year   = {2026},
  note   = {School of Information and Communication Technology (SoICT), Hanoi University of Science and Technology}
}
```
