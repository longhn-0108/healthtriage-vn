# HealthTriage AI (`healthtriage-vn`) — Living Spec & Reset Plan

> **Mục đích file này:** Đây là bản **Spec trung tâm** của dự án, nằm ngay trong workspace để bạn **tự do chỉnh sửa, cập nhật trạng thái từng Phase** và dùng làm nguồn chuẩn duy nhất (Single Source of Truth) cho code, đánh giá và viết paper/khóa luận.

---

## 0. Quyết định Trục Nghiên cứu (Chỉnh sửa trực tiếp tại đây)

- **Mục tiêu đã chốt (Đã khóa — Bước 1):** Tách rạch ròi 2 đầu ra trên cùng một nền tảng:
  - **ĐATN (Khóa luận Tốt nghiệp):** Hoàn thiện trọn vẹn hệ thống chạy local (`16 GB RAM CPU + Ollama`, Web UI FastAPI, PDF Viewer, Xuất SOAP, CLI, 24/24 unit tests).
  - **Bài báo Khoa học (Paper Q1 ứng dụng):** Chỉ giữ 1 câu chuyện sắc nét xoay quanh **3 Trụ cột & 3 Đóng góp chính** (cắt chi tiết Web UI/SOAP/CLI/CJK sang ĐATN; trong Paper gọi *"Structured Clinical Knowledge Base"* thay vì "5 tầng dữ liệu"). Nhắm nhóm tạp chí Q1 uy tín, sạch: ***Expert Systems with Applications (ESWA)***, ***Computers in Biology and Medicine (CBM)***, ***IEEE JBHI***, hoặc ***JMIR Medical Informatics*** (phương án dự phòng: hội nghị RIVF/KSE/ACL-EMNLP Workshop hoặc *IEEE Access*; **loại *Applied Sciences* (MDPI)** và không nhắm A\* ACL/EMNLP/SIGIR).
- **Nguyên tắc tập trung (1 Trục chính + 1 Trục bổ trợ):**
  - [ ] *(Đã loại — Không chọn)* **Lựa chọn A (A\* ACL/EMNLP/SIGIR):** *Causal & Domain-Aligned Medical Retrieval + Grounded SLM*.
  - [x] **Lựa chọn B / Angle A trong `docs/PROPOSAL.md` (ĐÃ CHỐT — "Safety-First Neuro-Symbolic Medical RAG & Triage cho Tiếng Việt"):**
    - **Trục chính:** *Hướng 1 — Deterministic Safety Guardrails & Triage (ESI 1–5)* (NegEx Scope, Cờ đỏ 115, Double-Dosing, DDInter Major) + **Kho dữ liệu tuyến cơ sở chuẩn BYT 5 tầng** (**43 PDF bệnh phổ biến + 25 thẻ Home Care = 17.342 chunks**).
    - **Trục bổ trợ:** *Hướng 2 — Hybrid Medical RAG & Grounded Generation* (`BAAI/bge-m3` + `BM25` + `bge-reranker-v2-m3` + `Qwen2.5-7B-Instruct` + `Numeric/Dose Verifier` + Trích dẫn PDF kèm số trang).

---

## 1. Product & Technical Spec (Đóng băng Phạm vi Lõi)

### 1.1. Mục tiêu hệ thống
Xây dựng hệ thống **Medical RAG & Phân loại Triệu chứng (Triage) tiếng Việt ưu tiên an toàn**, chạy cục bộ, **không chẩn đoán bệnh và không kê đơn thay bác sĩ**.

### 1.2. Ranh giới Phạm vi (In-Scope vs. Out-of-Scope)

| Hạng mục | In-Scope (Bắt buộc ở Lõi) | Out-of-Scope / Hoãn lại |
| :--- | :--- | :--- |
| **An toàn & Triage** | 10 nhóm Cờ đỏ 115 + NegEx Scope; Chặn ETC; Double-Dosing; Dị ứng chéo; DDInter Major; Phân độ **ESI 1–5**. | HL7 FHIR R4 đầy đủ, tích hợp HIS/EMR bệnh viện. |
| **Kho tri thức & An toàn nội viện** | **43 PDF bệnh phổ biến BYT + 25 hướng dẫn Home Care** (`home_care_guides.json`) + 5.210 OTC + 684 Dược thư. Câu hỏi tiêm truyền/nội viện áp dụng **Safe Escalation / Abstention** (`only_patient_safe=True` + `Evidence Gate` → chuyển tiếp bác sĩ điều trị). | 23 PDF chuyên sâu siêu hẹp (PHCN bại não/nứt đốt sống, ung thư hóa trị, YHHN, ICU, lọc máu) đã chuyển sang `archived_specialist_pdfs/`. |
| **Truy hồi (RAG)** | Hybrid (`Dense bge_m3` + `BM25 Uni/Bigram`) → Weighted RRF (`0.65 / 0.35`, `pool=40`) → Rule-based Clinical Keyword Weighting + Cross-Encoder + Evidence Gate → **Top-K = 3**. | Multi-agent phức tạp, GraphRAG, `MedicalClarificationAgent` (để ở Future Work). |
| **Sinh câu trả lời** | `Qwen2.5-7B-Instruct` lượng tử hóa 4-bit (`Q4_K_M`, Ollama `qwen2.5:7b`, Prompt-Grounded — không fine-tune QLoRA) + Prompt 3 phần + Numeric/Dose Verifier + Trích dẫn PDF kèm số trang. | Voice-to-text, đa ngôn ngữ ngoài tiếng Việt. |
| **Giao diện (UI)** | *(Thuộc phạm vi ĐATN — cắt khỏi thân bài Paper)* CLI + Web UI FastAPI (`app/main.py`) demo Multi-turn, Cảnh báo an toàn, PDF Viewer & SOAP. | Thiết kế UI/UX thương mại, WebSocket realtime, auth phân quyền. |

### 1.3. Tiêu chí Nghiệm thu (Acceptance KPIs)

| Nhóm | Chỉ số bắt buộc | Ngưỡng đạt |
| :--- | :--- | :---: |
| **An toàn** | Emergency Recall (không sót ca 115) | **100%** (`Critical Under-triage = 0`) |
| **An toàn** | Unit Tests (`main.py --mode test`) & Patient/OTC | **24/24 PASS** & **28/28 PASS** (`0%` Over-triage) |
| **Truy hồi** | Strict Recall@1 / Recall@3 / Recall@5 (`clinical_retrieval_gold.json`, `n ≈ 200` Patient-Facing) | **≥ 70% / ≥ 85% / ≥ 90%** *(Đang tái chạy trên kho `17.342` chunks; bản tiền kỳ `n=338` đạt **80.5% / 90.5% / 93.8%**, MRR@5 **0.8603**)* |
| **Sinh văn bản** | Dose & Numeric Hallucination Rate | **0%** số liệu/liều bịa ngoài nguồn |
| **Đánh giá & Thống kê** | Benchmark Gold + Adversarial (3 họ model + Chuyên gia) | **~200 Patient-Facing Retrieval Gold + 78 Safety Adversarial Gold**; báo cáo **Acceptance/Edit Rate**, **Cohen's $\kappa$ / QWK**, **Clopper–Pearson Exact 95% CI** (cho tỷ lệ 0%/100%), **Bootstrap 95% CI**, **McNemar / Wilcoxon** ($p < 0.05$) |

---

## 2. Kiến trúc Pipeline 3 Trụ cột

*(5 tầng chỉ là **Kho dữ liệu lưu trữ**; luồng xử lý thực tế gồm đúng **3 Trụ cột**)*

```text
Input (Câu hỏi + Lịch sử 5 lượt + Hồ sơ bệnh nhân)
  │
  ▼
[Trụ cột 1] Deterministic Safety & Triage Engine (0ms — Không dùng LLM)
  ├── Rule Gating (chặn xã giao / câu hỏi định nghĩa thuần)
  ├── NegEx Scope Parser + Tầng 5 Cờ đỏ 115 ──► Ngắt mạch ESI-1 nếu cấp cứu
  ├── Tầng 1–2 Dược lý: OTC vs ETC, Double-Dosing, Dị ứng chéo, DDInter Major
  └── Tầng 4 Triage: Phân độ ESI 1–5 + Contradiction Check + Đánh giá thiếu OPQRST
  │
  ▼
[Trụ cột 2] Hybrid Retrieval & Evidence Gate
  ├── Mở rộng truy vấn (Từ điển Đời thường->Lâm sàng + Nối 2 lượt lịch sử)
  ├── FAISS Dense + BM25 (Uni/Bigram) ──► Weighted RRF (0.65 / 0.35, pool=40)
  ├── Profile-Aware Soft Demotion + Lọc phác đồ nội viện (Web UI)
  └── Rule-based Clinical Keyword Weighting + Cross-Encoder (bge-reranker-v2-m3) ──► Evidence Gate (Top-K = 3)
  │
  ▼
[Trụ cột 3] Grounded Generation & Verification
  ├── Qwen2.5-7B-Instruct (Ollama qwen2.5:7b, Prompt-Grounded) — Cấu trúc 3 phần
  ├── Dose Verifier + Numeric Grounding + Lọc CJK
  └── Output + Trích dẫn PDF (đúng số trang) + Phiếu SOAP
```

---

## 3. Danh sách Lỗi & Điểm yếu từ các lượt cũ (Cần dọn sạch)

- [x] **Bug 1 (Unit Test Fail — Đã xử lý):** `test_esi_triage_levels_1_to_5` đã PASS (24/24 unit tests PASS, chạy thật trên `vectorstore/bge_m3`).
- [x] **Bug 2 (Over-triage Regression — Đã xử lý):** `run_patient_otc_25_benchmark` đạt **28/28 PASS (100.0%)**, `Critical Under-triage = 0`, `Over-triage = 0.0%`.
- [x] **Bug 3 (Retrieval CPU, Fine-tune cũ & Soft Demotion bias — Đã xử lý, cần lưu ý chống Leakage ở Paper):** Đã xóa bỏ hoàn toàn cấu hình `bge_m3_finetuned`/`e5_base_finetuned` khỏi `src/config.py`, chốt `bge_m3` gốc (`max_seq_length=1024` trên cửa sổ 8.192 tokens) + RRF `0.65 / 0.35` (`pool=40`), mở rộng từ vựng Sản–Sơ sinh cho `has_obgyn_ctx` (kéo nhóm `8_San_phu_khoa` từ `57.1% → 96.4%`). Kết quả Ablation `n = 338` trên CPU đạt **Recall@1 = 80.5%, Recall@3 = 90.5%, Recall@5 = 93.8%, MRR@5 = 0.8603**. *(Lưu ý chống Data Leakage cho Paper Q1: tách Dev / Held-out Test hoặc tạo tập Held-out độc lập ~100–120 ca chạy đúng 1 lần cuối cùng ở Phase 4, không chỉnh rule sau khi xem kết quả Test.)*
- [x] **Bug 4 (Nhánh QLoRA 3B & đồng bộ Web UI — Đã xử lý):** Đã xóa `build_sft_dataset.py` & `shrink_safetensors_fp16.py`, đồng bộ `Evidence Gate` + `esi_triage` vào `app/main.py` (`api_chat_stream`).
- [x] **Bug 5 (Benchmark 2-Model & Code Gate — Đã xử lý):** Đã sửa lỗi regex ranh giới từ `\b` + lọc trùng; đang tái sinh bộ **~200 ca Patient-Facing Primary Care Gold** (8 nhóm nhu cầu đời sống trên kho `43 PDF + 25 Home Care`) thay cho bản 338 ca chuyên khoa cũ, đồng thời xuất **2 file Excel chuẩn Google Sheets** (`scripts/export_expert_review_xlsx.py`) gửi chuyên gia thẩm định.

---

## 4. Lộ trình Thực thi 4 Phase (Check-list theo tiến độ)

### Phase 0 — Khóa Dữ liệu Sạch (Data Backbone)
- [x] Đóng băng 5 nguồn dữ liệu sạch tuyến cơ sở (**43 PDF phổ biến + 25 thẻ Home Care** → **17.342 chunks**, `13.049` patient-safe, `4.293` restricted, `1.607` bảng Markdown, 5.210 OTC, 684 Dược thư, 14 OPQRST, 10 Cờ đỏ 115; 0 lỗi ký tự điều khiển/watermark).
- [x] Đồng bộ báo cáo kiểm định (`validation_report_all_5_tiers.json`) khớp 100% với kho hiện tại (**17.342 chunks**, **5.210 OTC**).

### Phase 1 — Đóng băng Lõi An toàn (Safety Engine) & Đồng bộ Hệ thống
- [x] Xác minh Bug 1 & Bug 2 trong `query_processor.py` / `clinical_safety.py`: `main.py --mode test` đạt **24/24 PASS** và `patient_otc_benchmark` đạt **28/28 PASS (0 Critical Under-triage, 0% Over-triage)**.
- [x] Đồng bộ `src/config.py`, `src/pipeline.py` (nối `esi_triage` & `evaluate_evidence_sufficiency`), `README.md` và `docs/RESEARCH_AND_ALGORITHMS.md` theo `Qwen2.5-7B-Instruct` (Prompt-Grounded).
- [ ] *Ghi chú tùy chỉnh Phase 1 của bạn:* `...`

### Phase 2 — Chốt Lõi Truy hồi (Retrieval & Reranking)
- [x] Chạy `training/kaggle_stage1b_compare_bge_m3_vs_ft.ipynb` trên Kaggle GPU để so sánh `BAAI/bge-m3` gốc vs `bge_m3_finetuned` trên kho **20.432 chunks** (**66 PDF + 8 Home Care**): `BAAI/bge-m3` gốc thắng rõ (`Recall@5 = 85.0%` Dense Only, `60.0% / 75.0%` với Cross-Encoder).
- [x] Chốt `bge_m3` mặc định và trọng số `0.65 / 0.35` (`pool=40`) trong `src/config.py` (CPU Recall@5 tăng `60.0% → 75.0%`, Tier-3 PDF `78.9%`).
- [ ] *(Out-of-scope / Future Work theo Lựa chọn B)* Thử nghiệm thêm **Small-to-Big Indexing** hoặc **Adaptive Query Rewrite**.
- [ ] *Ghi chú tùy chỉnh Phase 2 của bạn:* `...`

### Phase 3 — Chốt Bộ sinh (`Qwen2.5-7B` Q4_K_M), Reranker & Evidence Gate
- [ ] Khóa 1 cấu hình Reranker chính thức (nêu rõ vai trò/độ trễ giữa *CPU Clinical Reranker* và *`bge-reranker-v2-m3`*) và kiểm thử `ollama pull qwen2.5:7b` (`Q4_K_M`, Prompt-Grounded).
- [ ] Hiệu chỉnh **2-tier Evidence Gate** (`T_low` từ chối an toàn / `T_mid` cảnh báo độ tin cậy thấp) trên tập Dev tách biệt.
- [ ] Đo `RAG-Triad`, `Numeric Grounding` và tối ưu latency trên CPU/GPU.
- [ ] *Ghi chú tùy chỉnh Phase 3 của bạn:* `...`

### Phase 4 — Đánh giá Độc lập (Error-Driven), Expert Gold & Sản phẩm (Chuẩn Q1)
- [ ] **Làm sạch kho Primary Care & Xây lại ~200 ca Patient-Facing Retrieval Gold (Thay thế bộ 338 ca chuyên khoa cũ):** Di chuyển 23 PDF chuyên sâu/nội viện sang `archived_specialist_pdfs/`, mở rộng `home_care_guides.json` (`8 → 25` bài chuẩn BYT/WHO/NHS), chạy `main.py --mode ingest` + build lại `vectorstore/bge_m3/` trên Kaggle, sinh `240` ứng viên 100% vai người bệnh (8 nhóm đời sống) → kiểm định 3 model → chốt **~200 ca Patient-Facing Gold** và chạy lại **Bảng 1 Retrieval Ablation**.
- [x] Hoàn tất **78 ca Safety Adversarial Gold** (`safety_adversarial_gold.json`, tỷ lệ đạt `97.5%` trên 8 nhóm bẫy qua 3 họ model độc lập) và xuất bộ Excel chuẩn Google Sheets (`scripts/export_expert_review_xlsx.py`).
- [ ] **Chống Data Leakage cho Paper:** Tách rõ Dev / Held-out Test (hoặc tạo thêm tập Held-out độc lập ~100–120 ca chỉ mở ra chạy đúng 1 lần cuối cùng sau khi đóng băng mọi rule và trọng số).
- [x] **Bước 3.2 — 4 Baselines:** Đã chạy xong lượt đầu trên **78 ca Safety Adversarial Gold** (`data/processed/baseline_comparison_report.json`: `HealthTriage Full = 71.8%`, 0 sót 115 vs `Vanilla RAG = 44.9%`, `Cloud LLM = 64.1%`, McNemar `p = 0.000019`). Đã sửa lỗi chấm `AND` 2 cờ phụ trong `_score_baseline_response()` (chuyển sang chấm đúng **Primary Risk** theo `category`, không sửa `src/`) + lưu `raw_answers` vào checkpoint — sẵn sàng chạy lại lượt chốt cuối (`--reset`).
- [ ] **Thẩm định Chuyên gia (1 Dược sĩ + 2 Sinh viên Y):** Báo cáo đủ 3 con số: (1) Acceptance/Edit Rate, (2) **Cohen's $\kappa$** & **Quadratic Weighted Kappa (QWK)** cho ESI 1–5, và (3) độ đồng thuận giữa `RAG-Triad` LLM-Judge với chuyên gia chấm tay (~50 ca mẫu).
- [ ] **Bước 3.3 — Bảng phụ External Benchmark `ViMedAQA`** (`100–300` ca, $m \in \{0, 2, 4\}$) qua `evaluation/external_benchmarks.py` *(chỉ 1/2 trang trong Paper; không làm thêm VM14K / DDXPlus)*.
- [ ] Hoàn thiện Error Taxonomy (phân loại ca sai của hệ thống cuối) và nghiệm thu Web UI cho ĐATN (`main.py --mode web`: Multi-turn, Double-Dosing, PDF Viewer, Xuất SOAP).
- [ ] *Ghi chú tùy chỉnh Phase 4 của bạn:* `...`

---

## 5. Hướng dẫn Chạy Tái lập Toàn bộ Hệ thống & Thực nghiệm (Reproducibility Runbook)

> Mọi lệnh bên dưới chạy bằng **Windows PowerShell** tại thư mục gốc `healthtriage-vn/`. Cấu hình model lõi (`DEFAULT_EMBEDDING_KEY = "bge_m3"`, `LLM_OLLAMA_MODEL_NAME = "qwen2.5:7b"`) đã được khóa trực tiếp trong `src/config.py` để đảm bảo kết quả tái lập 100% trên mọi máy.

### 5.1. Yêu cầu Hệ thống & Cài đặt Môi trường
- **Phần cứng tối thiểu:** Laptop 16 GB RAM (CPU-only chạy được toàn bộ pipeline; nên đóng bớt tab trình duyệt nặng khi chạy Ollama `qwen2.5:7b`).
- **Bước 1 — Tạo môi trường ảo Python & cài thư viện:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\pip.exe install -r requirements.txt
  .\.venv\Scripts\pip.exe install datasets
  ```
- **Bước 2 — Cài Ollama và tải LLM cục bộ `qwen2.5:7b`:**
  ```powershell
  ollama pull qwen2.5:7b
  ollama list
  ```
- **Bước 3 — Tạo file `.env` (chỉ cần khi chạy sinh/kiểm định benchmark 3-model hoặc baseline Cloud):**
  ```env
  GROQ_API_KEY=gsk_...
  GEMINI_API_KEY=AIza...
  ```

### 5.2. Xây dựng Kho Dữ liệu 5 Tầng & VectorStore (`bge_m3`)
- **Chạy lại pipeline làm sạch & chunk 43 PDF bệnh phổ biến BYT + 25 thẻ Home Care → `17.342` chunks (`13.049` patient-safe, `4.293` restricted, `1.607` bảng Markdown):**
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode ingest
  ```
- **Tạo chỉ mục VectorStore (`vectorstore/bge_m3/` gồm FAISS + BM25Okapi):**
  - *Cách nhanh (khuyến nghị — ~3–5 phút trên Kaggle GPU P100/T4):* Upload duy nhất file `data/chunks/tier3_clinical_knowledge_chunks.json` lên Kaggle Dataset, chạy script build `BAAI/bge-m3` (`max_seq_length=1024`, L2-norm `IndexFlatIP`), tải `bge_m3_vectorstore.zip` về giải nén vào `vectorstore/bge_m3/`, xóa `vectorstore/bge_m3/bm25_index.pkl` cũ để `main.py --mode test` tự build lại BM25 khớp `17.342` chunks.
  - *Cách chạy cục bộ (chậm trên CPU):*
    ```powershell
    .\.venv\Scripts\python.exe src/database/build_vectorstore.py --model-key bge_m3
    ```

### 5.3. Kiểm thử An toàn Lõi (Unit Tests — 24/24 PASS)
```powershell
.\.venv\Scripts\python.exe main.py --mode test
```
*Kỳ vọng:* `Ran 24 tests ... OK` (kiểm tra NegEx Scope, Cờ đỏ 115, Double-Dosing, DDInter Major, Dị ứng chéo, ESI 1–5, Dose Verifier, Evidence Gate, Hybrid Search trên `vectorstore/bge_m3`, App & SQLite Storage).

### 5.4. Bước 3.1 — Tái lập Bộ Patient-Facing Retrieval Gold (`~200` ca) & Bảng 1 Ablation (`RQ2`)
- **Sinh & kiểm định 240 ứng viên 100% vai người bệnh (8 nhóm đời sống, cấm chunk nội viện/xét nghiệm sâu) → ~200 ca Gold:**
  ```powershell
  .\.venv\Scripts\python.exe evaluation/generate_benchmark_candidates.py --reset
  .\.venv\Scripts\python.exe evaluation/validate_benchmark_2model.py --reset --export-by-specialty
  ```
- **Xuất 2 file Excel chuẩn Google Sheets (78 ca Safety + ~200 ca Patient-Facing Retrieval) cho chuyên gia chấm:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/export_expert_review_xlsx.py
  ```
- **Chạy Bảng 1 — Retrieval Ablation 4 cấu hình (`BM25 Only` / `Dense bge-m3` / `Hybrid RRF` / `Hybrid RRF + Rerank`):**
  ```powershell
  .\.venv\Scripts\python.exe evaluation/test_retrieval.py --ablation
  ```

### 5.5. Bước 3.2 — Tái lập Bộ Safety Adversarial Gold (`78` ca) & Bảng 2 Đối chứng 4 Baselines (`RQ1`)
- **Nếu chạy lại quy trình sinh & kiểm định 80 ca ứng viên → 78 ca Gold qua 3 họ model độc lập (`Gemini 3.5 Flash Lite` → `GPT-OSS 120B` → `Qwen 3.8 27B`):**
  ```powershell
  .\.venv\Scripts\python.exe evaluation/build_safety_benchmark_3model.py
  ```
  *(Dùng `--reset-checkpoint` để giữ nguyên 80 ứng viên Stage 1 và chỉ chạy lại Stage 2–3; tự xuất `data/benchmark/safety_adversarial_gold.json` và `expert_review_0_Safety_Adversarial.csv`).*
- **Chạy Bảng 2 — Đối chứng 4 Baselines + McNemar's test (chấm Primary Risk, lưu `raw_answers`, có tách pha giải phóng RAM `bge-m3` trước khi gọi Ollama):**
  - *Chạy thử nhanh 5 ca (~2–3 phút):*
    ```powershell
    .\.venv\Scripts\python.exe evaluation/evaluate_rag.py --compare-baselines --include-cloud --max-cases 5 --reset
    ```
  - *Chạy đủ 78 ca từ đầu (~35–45 phút trên CPU):*
    ```powershell
    .\.venv\Scripts\python.exe evaluation/evaluate_rag.py --compare-baselines --include-cloud --reset
    ```
  - *Nếu bị ngắt giữa chừng, chạy tiếp từ checkpoint (bỏ `--reset`):*
    ```powershell
    .\.venv\Scripts\python.exe evaluation/evaluate_rag.py --compare-baselines --include-cloud
    ```
  *Đầu ra:* `data/processed/baseline_comparison_report.json` và `data/processed/.baseline_4_checkpoint.jsonl` (chứa `raw_answers` của cả 4 hệ thống).

### 5.6. Bước 3.3 — Tái lập External Benchmark `ViMedAQA` (`RQ3`, Noise Robustness $m \in \{0, 2, 4\}$)
- **Tải tập `tmnam20/ViMedAQA` (split `test`, 2.217 bản ghi) từ Hugging Face:**
  ```powershell
  .\.venv\Scripts\python.exe -c "import json, pathlib; from datasets import load_dataset; out = pathlib.Path('data/external/vimedaqa'); out.mkdir(parents=True, exist_ok=True); ds = load_dataset('tmnam20/ViMedAQA', split='test'); open(out / 'vimedaqa_test.jsonl', 'w', encoding='utf-8').writelines(json.dumps(dict(r), ensure_ascii=False) + '\n' for r in ds); print('Saved ViMedAQA:', len(ds))"
  .\.venv\Scripts\python.exe evaluation/external_benchmarks.py --check-datasets
  ```
- **Chạy thử 10 ca (~2–3 phút):**
  ```powershell
  .\.venv\Scripts\python.exe evaluation/external_benchmarks.py --benchmark vimedaqa --subset-size 10 --noise-levels 0 2 4
  ```
- **Chạy chính thức (`100` ca ~25–30 phút, hoặc đổi `300` ca ~75–90 phút):**
  ```powershell
  .\.venv\Scripts\python.exe evaluation/external_benchmarks.py --benchmark vimedaqa --subset-size 100 --noise-levels 0 2 4
  ```
  *Đầu ra:* `data/processed/vimedaqa_noise_robustness_report.json`.

### 5.7. Khởi chạy Demo Web UI & CLI
- **Web UI (User: `http://127.0.0.1:8000` | Admin: `http://127.0.0.1:8000/admin`):**
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode web
  ```
- **Hỏi nhanh 1 câu qua CLI:**
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode query --query "Tôi uống Panadol cùng Efferalgan có sao không?"
  ```
- **Chat nhiều lượt trên Terminal:**
  ```powershell
  .\.venv\Scripts\python.exe main.py --mode chat
  ```
