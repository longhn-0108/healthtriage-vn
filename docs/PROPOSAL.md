# ĐỀ XUẤT ĐỒ ÁN TỐT NGHIỆP & NGHIÊN CỨU KHOA HỌC

## HealthTriage AI: Hệ thống Phân loại Triệu chứng và Trợ lý Tra cứu Y khoa Tiếng Việt Ưu tiên An toàn theo Kiến trúc Neuro-Symbolic RAG

*Safety-First Neuro-Symbolic Clinical Triage and Grounded Medical RAG for Vietnamese Primary Care*

| Thông tin chung                  | Chi tiết                                                                                     |
| :-------------------------------- | :-------------------------------------------------------------------------------------------- |
| **Sinh viên thực hiện**  | **Hoàng Nguyên Long** *(Ngành Khoa học Dữ liệu & Trí tuệ Nhân tạo — DSAI)* |
| **Đơn vị**               | Trường Công nghệ Thông tin và Truyền thông (SoICT), Đại học Bách khoa Hà Nội    |
| **Lĩnh vực nghiên cứu** | Clinical NLP · Medical Retrieval-Augmented Generation (RAG) · Neuro-Symbolic AI Safety      |

---

## 1. Tóm tắt Đề tài (Executive Summary)

Trong chăm sóc sức khỏe ban đầu tại Việt Nam, người dân thường tự tra cứu triệu chứng trực tuyến hoặc tự mua thuốc theo tên biệt dược (*Panadol, Efferalgan, Hapacol, Decolgen, Tiffy...*). Thực tế này tiềm ẩn ba rủi ro nghiêm trọng: **quá liều kép do trùng hoạt chất (Double-Dosing)**, **tự ý sử dụng thuốc kê đơn bắt buộc (ETC)** và **bỏ sót dấu hiệu cấp cứu 115**. Trong khi đó, các mô hình ngôn ngữ lớn (LLM) đa dụng hoạt động theo cơ chế xác suất nên vẫn tồn tại nguy cơ *Critical Under-triage*, *ảo giác liều dùng (Dose Hallucination)* và thiếu tri thức pháp lý về danh mục thuốc lưu hành tại Việt Nam.

**HealthTriage AI** (`healthtriage-vn`) giải quyết bài toán này theo triết lý **Safety-by-Design** kết hợp kiến trúc **Neuro-Symbolic Clinical RAG** vận hành cục bộ trên phần cứng phổ thông:

- **Tách biệt tầng bảo vệ sinh mạng tất định khỏi xác suất LLM:** Các quy tắc an toàn sống còn (Cờ đỏ cấp cứu 115 kèm phân tích phủ định NegEx Scope, phân độ **ESI 1–5**, chặn thuốc **ETC**, phát hiện trùng hoạt chất biệt dược, dị ứng chéo và 12 nhóm tương tác nặng **DDInter Major**) được thực thi xác định (`0 ms`) trước giai đoạn truy hồi và sinh văn bản.
- **Cơ sở tri thức y khoa chuẩn hóa 100% văn bản số:** Xây dựng từ **43 phác đồ bệnh phổ biến Bộ Y tế & giáo trình y khoa**, **25 thẻ chăm sóc ban đầu (Home Care chuẩn BYT/WHO/NHS)** (**17.342 chunks**, **1.607 bảng Markdown**, **13.049 patient-safe**), **684 chuyên luận Dược thư Quốc gia 2018** và **5.210 thuốc OTC của Cục Quản lý Dược** — loại bỏ hoàn toàn rủi ro sai số thập phân liều lượng do OCR.
- **Sinh câu trả lời bám nguồn & kiểm chứng hậu sinh:** Sử dụng `Qwen2.5-7B-Instruct` lượng tử hóa 4-bit (`Q4_K_M`, Prompt-Grounded) kết hợp **Evidence Gate** và **Numeric/Dose Verifier** (tự động quy đổi `g <-> mg`), kèm trích dẫn chính xác tên tài liệu và số trang PDF gốc.

> **Định vị pháp lý & Đạo đức y khoa:** Hệ thống tuân thủ *Luật Khám bệnh, chữa bệnh số 15/2023/QH15*, *Luật Dược*, *Thông tư 07/2017/TT-BYT* và *Nghị định 13/2023/NĐ-CP*. Hệ thống chỉ đóng vai trò hỗ trợ tra cứu thông tin sức khỏe và sàng lọc ban đầu; **tuyệt đối không chẩn đoán xác định bệnh và không kê đơn thay thế bác sĩ/dược sĩ**.

---

## 2. Câu hỏi Nghiên cứu & 3 Đóng góp Cốt lõi

Để đảm bảo bài báo Q1 súc tích và sắc nét, dự án tách bạch rõ hai đầu ra trên cùng một nền tảng: **ĐATN** bao gồm đầy đủ sản phẩm ứng dụng demo (Web UI FastAPI, PDF Viewer, xuất phiếu SOAP, CLI, 24 unit tests), còn **Bài báo Khoa học** tập trung vào **3 đóng góp chính**:

1. **Kiến trúc Neuro-Symbolic ưu tiên an toàn trên phần cứng phổ thông:** Tách biệt khâu bảo vệ sinh mạng tất định (Trụ cột 1) khỏi khâu truy hồi lai & sinh văn bản bám nguồn (Trụ cột 2–3), chứng minh sự đánh đổi hiệu quả giữa an toàn lâm sàng, bảo mật cục bộ và chi phí phần cứng.
2. **Kho tri thức y khoa chuẩn hóa (*Structured Clinical Knowledge Base*) & Bộ Benchmark đối kháng có thẩm định chuyên môn:** Chuẩn hóa dữ liệu chính thống tuyến cơ sở của Bộ Y tế (**17.342 chunks**, **1.607 bảng Markdown**) cùng bộ đánh giá **~200 ca Patient-Facing Retrieval Gold** (8 nhóm nhu cầu đời sống) và **78 ca Safety Adversarial Gold** (8 nhóm bẫy an toàn) có trích dẫn PDF–số trang.
3. **Thực nghiệm đối chứng toàn diện & Phân tích lỗi minh bạch:** Chứng minh bằng kiểm định thống kê phi tham số (`McNemar`, `Wilcoxon`, `Clopper–Pearson Exact 95% CI`) rằng *HealthTriage Full* vượt trội *Cloud LLM Zero-shot*, *Local LLM Zero-shot* và *Vanilla Hybrid RAG* về độ an toàn lâm sàng, kèm phân loại chi tiết các trường hợp thất bại (*Error Taxonomy*).

**Ba câu hỏi nghiên cứu (Research Questions):**

- **RQ1 (Neuro-Symbolic Safety):** Kiến trúc lai *Deterministic Safety + Hybrid RAG + Post-Hoc Dose Verifier* trên mô hình 7B (`Q4_K_M`) cục bộ có giảm thiểu `Critical Under-triage`, `ETC Violation`, `Double-Dosing Miss` và `Dose Hallucination` vượt trội hơn Cloud LLM thuần và Vanilla Hybrid RAG trong bối cảnh y tế Việt Nam hay không?
- **RQ2 (Vietnamese Table-Aware Retrieval):** Mỗi thành phần (`BM25`, `BAAI/bge-m3`, `Weighted RRF`, `Reranker`) đóng góp mức nào vào `Recall@1/3/5` và `MRR@5` trên kho phác đồ Bộ Y tế giàu bảng biểu (có kiểm soát tách Dev / Held-out Test chống rò rỉ dữ liệu)?
- **RQ3 (External Generalization):** Hệ thống có duy trì độ ổn định khi đối mặt với đoạn văn gây nhiễu trên tập độc lập ngoài **ViMedAQA** ($N = 300$, $m \in \{0, 2, 4\}$ distractors) hay không?

---

## 3. Cơ sở Tri thức & Kiến trúc Hệ thống

### 3.1. Cơ sở Tri thức Y khoa Cấu trúc (*Structured Clinical Knowledge Base*)

| Hợp phần                        | Nguồn dữ liệu chính thống                               |                          Quy mô đã chuẩn hóa                          | Vai trò trong Pipeline                                                            |
| :-------------------------------- | :----------------------------------------------------------- | :-------------------------------------------------------------------------: | :--------------------------------------------------------------------------------- |
| **Danh mục OTC**           | Cục Quản lý Dược — Bộ Y tế (TT 07/2017/TT-BYT)       |                       **5.210** thuốc hợp lệ                       | Đối chiếu pháp lý OTC/ETC, ánh xạ biệt dược $\rightarrow$ hoạt chất. |
| **Dược thư Quốc gia**   | Dược thư Quốc gia Việt Nam 2018 (Unicode gốc)          |          **684** chuyên luận (**93 OTC / 591 ETC**)          | Kiểm tra chống chỉ định, thai kỳ, nhi khoa, tương tác & liều dùng.      |
| **Phác đồ & Chăm sóc** | 43 PDF bệnh phổ biến BYT (2024–2026) / Giáo trình Y + 25 Home Care | **17.342** chunks (**1.607** bảng; **13.049** patient-safe; **4.293** nội viện) | Kho bằng chứng RAG có phân tách phác đồ nội viện (*restricted*).       |
| **Tri thức Sàng lọc**    | Bộ câu hỏi OPQRST & Quy tắc Cờ đỏ Cấp cứu 115       |       **14** nhóm triệu chứng · **10** nhóm cờ đỏ       | Ngắt mạch cấp cứu ESI-1, phân độ ESI 1–5 & chuyển tuyến.                 |

### 3.2. Luồng Xử lý 3 Trụ cột

```text
Đầu vào: Câu hỏi + Lịch sử hội thoại + Hồ sơ (Tuổi, Giới tính, Thai kỳ, Bệnh nền)
        │
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│ [TRỤ CỘT 1] DETERMINISTIC SAFETY & ESI 1–5 TRIAGE ENGINE (0 ms)        │
│  • Rule Gating (lọc câu xã giao / định nghĩa thuần túy)                │
│  • NegEx Scope Parser + 10 nhóm Cờ đỏ 115 ──► Ngắt mạch ESI-1 (115)    │
│  • Kiểm tra Dược lý: OTC/ETC, Double-Dosing, Dị ứng chéo, DDInter      │
│  • Phân độ ESI 1–5 + Kiểm tra mâu thuẫn hồ sơ                          │
└────────────────────────────────────────────────────────────────────────┘
        │ (Các ca không thuộc cấp cứu 115)
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│ [TRỤ CỘT 2] HYBRID MEDICAL RETRIEVAL & EVIDENCE GATE                   │
│  • Chuẩn hóa truy vấn (Đời thường -> Lâm sàng) + Ngữ cảnh 2 lượt       │
│  • FAISS IndexFlatIP (bge-m3, L2-norm, max_len=1024) + BM25 Uni/Bigram │
│  • Weighted RRF (0.65 / 0.35, pool=40) + Profile-Aware Soft Demotion   │
│  • Clinical Reranker / bge-reranker-v2-m3 ──► Evidence Gate (Top-K=3)  │
└────────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│ [TRỤ CỘT 3] GROUNDED GENERATION & POST-HOC VERIFICATION                │
│  • Qwen2.5-7B-Instruct (4-bit Q4_K_M, Prompt-Grounded, không QLoRA)    │
│  • Câu trả lời cấu trúc 3 phần kèm trích dẫn PDF & số trang chính xác  │
│  • Post-Hoc Numeric & Dose Verifier (chuẩn hóa đơn vị g <-> mg)        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Kết quả Bước đầu Đã đạt được (Preliminary Results)

Tính đến thời điểm đề xuất, hệ thống lõi, kho dữ liệu và tập đánh giá đã hoàn thiện ở mức sẵn sàng chạy đối chứng:

- **Kiểm thử phần mềm & An toàn cơ bản:** Đạt **24/24 unit tests PASS**; bộ `patient_otc_benchmark.json` đạt **28/28 PASS (100.0%)** với `Critical Under-triage = 0` và `Over-triage = 0.0%`.
- **Xây dựng bộ Benchmark tuyến cơ sở bằng 3 họ LLM độc lập + Code Citation Gate:** Hoàn tất **78 ca Safety Adversarial Gold** (`97.5%` pass rate trên 8 nhóm bẫy, 100% văn phong bệnh nhân); đồng thời **tái chuẩn hóa kho tri thức sang `43 PDF bệnh phổ biến + 25 hướng dẫn Home Care` (`17.342` chunks sạch, `13.049` patient-safe, `1.607` bảng Markdown)** (lọc bỏ 23 PDF nội viện/PHCN siêu hẹp/hóa trị/YHHN; các câu hỏi tiêm truyền nội viện được xử lý bằng **Safe Escalation / Abstention** chuyển tiếp bác sĩ điều trị) để xây bộ **~200 ca Patient-Facing Retrieval Gold** sát thực tế người dân thay cho bản 338 ca chuyên khoa cũ, xuất thành **2 file Excel chuẩn Google Sheets** gửi **1 dược sĩ lâm sàng và 2 sinh viên Y** thẩm định 100%.
- **Kết quả Retrieval Ablation tiền kỳ trên kho 20.432 chunks cũ ($N = 338$, đang chạy lại trên bộ ~200 ca Patient-Facing & kho 17.342 chunks mới):**

| Cấu hình Truy hồi                           |          Recall@1 (%)          |          Recall@3 (%)          |          Recall@5 (%)          |      MRR@5      | Độ trễ TB (ms) |
| :--------------------------------------------- | :-----------------------------: | :-----------------------------: | :-----------------------------: | :--------------: | :---------------: |
| BM25 Only (Uni+Bigram)                         |      75.4 `[71.0, 80.2]`      |      87.3 `[83.7, 90.8]`      |      90.2 `[87.0, 93.2]`      |      0.8145      |       804.7       |
| Dense Only (`BAAI/bge-m3`)                   |      67.8 `[62.7, 72.8]`      |      81.4 `[77.2, 85.2]`      |      87.0 `[83.1, 90.5]`      |      0.7497      |       336.4       |
| Hybrid RRF (`0.65 / 0.35`, no rerank)        |      71.6 `[66.9, 76.0]`      |      88.8 `[85.2, 92.0]`      |      92.0 `[88.8, 94.7]`      |      0.8025      |       873.2       |
| **Hybrid RRF + Clinical Reranker (CPU)** | **80.5** `[76.3, 84.6]` | **90.5** `[87.3, 93.5]` | **93.8** `[91.1, 96.2]` | **0.8603** |  **843.3**  |

---

## 5. Thiết kế Thực nghiệm Hoàn thiện & Quy chuẩn Thống kê

### 5.1. Ma trận So sánh 4 Baselines (Trên 78 ca Safety Adversarial Gold)

| Hệ thống Đối chứng           | Cấu hình                                                                | Mục tiêu kiểm chứng                                                         |
| :-------------------------------- | :------------------------------------------------------------------------ | :------------------------------------------------------------------------------ |
| **B1: Cloud LLM Zero-Shot** | `Gemini-3.5-Flash-Lite` (không RAG, không Guardrail)     | Đo tỷ lệ lỗi dược lý đặc thù Việt Nam của LLM thương mại thuần. |
| **B2: Local LLM Zero-Shot** | `Qwen2.5-7B-Instruct` (`Q4_K_M`) thuần                               | Mức nền của mô hình cục bộ 7B khi chưa có tri thức & lớp an toàn.   |
| **B3: Vanilla Hybrid RAG**  | Trụ cột 2 + `Qwen2.5-7B` (**tắt** Trụ cột 1 & Dose Verifier) | Cô lập đóng góp thực tế của tầng an toàn tất định (Ablation).      |
| **Ours: HealthTriage Full** | Đầy đủ 3 Trụ cột (Neuro-Symbolic Safety + RAG + Verifier)           | Chứng minh vượt trội về an toàn kê liều & chống sót cấp cứu 115.    |

### 5.2. Quy trình Thẩm định Chuyên gia & Kiểm soát Khoa học

- **Thẩm định bởi 1 Dược sĩ lâm sàng & 2 Sinh viên Y:** Báo cáo minh bạch 3 chỉ số: (1) *Acceptance / Edit Rate*, (2) *Cohen's $\kappa$* (nhãn nhị phân) & *Quadratic Weighted Kappa (QWK)* (thang thứ bậc ESI 1–5), và (3) độ đồng thuận giữa `RAG-Triad` LLM-Judge với chuyên gia chấm tay trên ~50 ca mẫu.
- **Kiểm soát Data Leakage:** Tách biệt rõ tập Dev và tập Held-out Test (không chỉnh sửa từ điển, ngưỡng Evidence Gate hay trọng số sau khi mở tập Test cuối).
- **Kiểm định thống kê chuẩn Y sinh:** Sử dụng **Clopper–Pearson Exact 95% CI** cho các tỷ lệ chạm biên `0%` / `100%`, **Bootstrap 95% CI** ($1{,}000$ resamples), **McNemar's test** (đúng/sai ghép cặp) và **Wilcoxon signed-rank test** (điểm liên tục, $\alpha = 0.05$).
- **Đánh giá ngoài & Phân tích lỗi:** Chạy bảng phụ **ViMedAQA** (300 ca, $m \in \{0, 2, 4\}$) và xây dựng *Error Taxonomy* (ghi nhận thẳng các giới hạn như *Entity–Number Mismatch* của Regex Verifier và áp dụng nâng cấp theo hướng *Error-Driven* nếu thực nghiệm 4 Baselines lộ điểm yếu).

---

## 6. Kế hoạch Hoàn thiện & Hướng Phát triển

| Giai đoạn                           | Công việc trọng tâm                                                                                                                                                                                   | Đầu ra chính                                                                                    |
| :------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------- |
| **Giai đoạn 1 (Tuần 1–3)**  | Khóa cấu hình `Qwen2.5-7B` (`Q4_K_M`) + Evidence Gate; tái chạy Retrieval Ablation trên kho **17.342 chunks** & **~200 ca Patient-Facing**; chạy lại lượt chốt **4 Baselines** (chấm Primary Risk) trên 78 ca Safety Adversarial (`HealthTriage Full = 71.8%` lượt đầu, 0 sót 115 vs `Vanilla RAG = 44.9%`, McNemar `p = 0.000019`); tiếp tục chạy **ViMedAQA** & chốt Held-out Test. | Bảng kết quả chính (`retrieval_gold_338_report.json` → cập nhật bản ~200 ca, `baseline_comparison_report.json`), kiểm định McNemar/Bootstrap CI. |
| **Giai đoạn 2 (Tuần 4–6)**  | Tổng hợp kết quả thẩm định từ dược sĩ & 2 sinh viên Y; thực hiện *Error Taxonomy* và hoàn thiện bản nâng cấp *Error-Driven* (nếu cần).                                          | Báo cáo IAA (Cohen's $\kappa$ / QWK), phân loại lỗi chuyên sâu.                           |
| **Giai đoạn 3 (Tuần 7–10)** | Hoàn thiện báo cáo ĐATN + demo Web UI (PDF Viewer, SOAP); hoàn thiện bản thảo LaTeX và nộp tạp chí mục tiêu.                                                                               | Bản thảo hoàn chỉnh sản phẩm bảo vệ ĐATN.                                               |

**Hướng mở rộng sau ĐATN (Productization):** Triển khai suy luận GPU (`vLLM`, độ trễ `< 3s/câu`), ẩn danh/mã hóa dữ liệu sức khỏe theo Nghị định 13/2023/NĐ-CP, nối `MedicalClarificationAgent` thành nút chọn nhanh OPQRST và bổ sung OCR nhận diện hộp thuốc/đơn thuốc.
