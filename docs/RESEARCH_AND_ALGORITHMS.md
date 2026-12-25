# Kiến trúc Thuật toán, Mô hình & Cơ sở Khoa học (HealthTriage AI)

Tài liệu này tổng hợp toàn bộ **thuật toán (Algorithms)**, **mô hình (Models)**, **hướng nghiên cứu** và **ánh xạ trực tiếp từ các bài báo khoa học** đang được triển khai thực tế trong mã nguồn `healthtriage-vn`.

---

## 1. Kiến trúc Tổng thể & Hướng Nghiên cứu

**HealthTriage AI** được thiết kế theo hướng **Safety-First Hybrid Medical RAG & Triage** (kiến trúc kho dữ liệu 5 tầng kết hợp 3 trụ cột xử lý mô-đun):

1. **Trụ cột 1 — Bộ máy An toàn & Chính sách Thuốc Xác định (Deterministic Safety & Drug Policy Engine):**
   - Triết lý: *Không giao quyết định an toàn sinh mạng (cấp cứu 115, dị ứng chéo, tương tác thuốc nặng, phân độ ESI) cho xác suất của LLM.*
   - Thành phần: `QueryProcessor` ([query_processor.py](../src/retrieval/query_processor.py)), `clinical_safety.py` ([clinical_safety.py](../src/retrieval/clinical_safety.py)).
2. **Trụ cột 2 — Bộ máy Truy hồi Lai & Sàng lọc Bằng chứng (Hybrid Medical Retrieval + Evidence Gate):**
   - Kết hợp Dense Bi-Encoder (`BAAI/bge-m3`), Sparse Lexical (`BM25Okapi` Unigram + Bigram y khoa tiếng Việt), Weighted Reciprocal Rank Fusion (RRF `0.65 / 0.35`, `pool=40`), Profile-Aware Soft Demotion, Rule-based Clinical Keyword Weighting, Cross-Encoder Reranker và Cổng Đủ Bằng Chứng (`evaluate_evidence_sufficiency`).
   - Thành phần: `LocalVectorStore` ([vector_db.py](../src/database/vector_db.py)), `MedicalHybridRetriever` ([retriever.py](../src/retrieval/retriever.py)), `CrossEncoderReranker` ([reranker.py](../src/retrieval/reranker.py)).
3. **Trụ cột 3 — Sinh Câu trả lời Có Bằng chứng & Kiểm chứng Hậu sinh (Grounded Generation & Verification):**
   - Sử dụng **`Qwen2.5-7B-Instruct`** (`ollama qwen2.5:7b`, Prompt-Grounded) kết hợp kiểm chứng số liệu liều dùng hậu sinh (`verify_generated_doses`, `verify_numeric_grounding`), và xuất phiếu tóm tắt SOAP.
   - Thành phần: `PromptBuilder` ([prompt.py](../src/generation/prompt.py)), `dose_verifier.py` ([dose_verifier.py](../src/generation/dose_verifier.py)), `HealthTriageRAGPipeline` ([pipeline.py](../src/pipeline.py)).
   - *Future Work (chưa nối vào Web UI/pipeline chính):* `MedicalClarificationAgent` ([clarifier.py](../src/agent/clarifier.py)) cho hỏi làm rõ OPQRST đa lượt tương tác.

---

## 2. Danh mục Thuật toán (Algorithms) đang áp dụng & Nguồn Paper

| Nhóm | Thuật toán / Cơ chế | Công thức / Logic cốt lõi | Nguồn Paper / Chuẩn | Vị trí cài đặt |
| :--- | :--- | :--- | :--- | :--- |
| **Gating & Routing** | Regex Chitchat & Definition Gating | Chặn câu chào hỏi/cảm ơn ngắn (`0ms`, bỏ qua retrieval) và loại câu hỏi định nghĩa thuần túy (*"đột quỵ là gì"*) khỏi kích hoạt nhầm 115. | Lấy cảm hứng từ **MRD-RAG** *(arXiv:2504.07724)* & **Modular RAG** *(arXiv:2407.21059)* | `query_processor.py` (`CHITCHAT_ACK_REGEX`, `INFORMATIONAL_DEFINITION_REGEX`) |
| **Safety NLP** | NegEx Scope Parser | Tách câu theo mệnh đề (`nhưng, mà còn, tuy nhiên`), bảo vệ cụm khẳng định (`không chỉ`, `không ngừng`, `không giảm`) trước khi loại phủ định. | **NegEx** *(Chapman et al.)* & **MedGemma Bypass Study** *(2026)* | `query_processor.py` (`strip_negated_red_flags_scoped`) |
| **Triage chuẩn quốc tế** | Deterministic ESI 1–5 Classifier | Phân tầng ưu tiên **Emergency Severity Index (ESI 1–5)** dựa trên Cờ đỏ 115 (ESI-1), Cảnh báo CRITICAL/Double-Dosing/Sốt $\ge 39^\circ\text{C}$ (ESI-2), ETC/Kéo dài/Thiếu OPQRST (ESI-3), OTC nhẹ (ESI-4), Chitchat/Kiến thức thuần (ESI-5). | **ESI Triage Protocol** / **VMEC-02** & **Kauro** *(2026, Deterministic Safety)* | `clinical_safety.py` (`classify_esi_level`) |
| **Dược lý An toàn** | Double-Dosing, Dị ứng chéo, DDInter Major & Contradiction Check | Gom nhóm theo `monograph_id` bắt trùng hoạt chất $\ge 2$ biệt dược; đối chiếu Dược thư 2018 + Thông tư 07/2017/TT-BYT; kiểm tra 12 nhóm tương tác **DDInter Major**; phát hiện mâu thuẫn giới tính/tuổi/lịch sử sốt. | **DoseBench** *(2026)*, **Drug Safety Agents** *(2026)* & **DDInter** | `query_processor.py`, `clinical_safety.py` (`evaluate_clinical_safety`, `detect_context_contradictions`) |
| **Query Expansion** | Dictionary-based Colloquial-to-Clinical Expansion | Mở rộng thuật ngữ đời thường sang thuật ngữ lâm sàng khi truy hồi (*"nóng rát sau xương ức, ợ chua"* $\rightarrow$ *trào ngược GERD*) qua từ điển ánh xạ mà không bịa thêm triệu chứng. | Lấy cảm hứng từ **MRD-RAG** *(arXiv:2504.07724, Dual-View)* | `query_processor.py` (`COLLOQUIAL_TO_CLINICAL_HINTS`, `build_clinical_retrieval_query`) |
| **Chunking & Ingestion** | Watermark Stripping + Table-Aware Semantic Chunking | Xóa chữ ký số xoay dọc in-memory (`graphics=0`), trích bảng Markdown qua `page.find_tables()`, tách chunk 400–1.100 ký tự kèm overlap ~120 ký tự biên câu và khử trùng MD5. | **Modular RAG** *(arXiv:2407.21059, Indexing / Sliding Window + Table Parsing)* | `loader.py`, `cleaner.py`, `chunker.py` |
| **Sparse Indexing** | Vietnamese Medical BM25Okapi | Tokenize tiếng Việt lọc stopword y khoa + kết hợp **Unigram + Bigram** (`đái_tháo`, `tháo_đường`, `huyết_áp`). | **Modular RAG** *(arXiv:2407.21059, Sparse Retriever)* | `vector_db.py` (`tokenize_vi_medical`) |
| **Hybrid Fusion** | Weighted Reciprocal Rank Fusion (RRF) + Profile-Aware Soft Demotion | $S_{\text{RRF}}(d) = \frac{w_{\text{dense}}}{k + r_{\text{dense}}(d)} + \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)}$ với $w_{\text{dense}} = 0.65, w_{\text{bm25}} = 0.35, k = 60$, pool=40; giảm trọng số Sản/Nhi/Da liễu/Tâm thần khi hồ sơ/câu hỏi không liên quan; khóa `Top-K = 3` ($m \le 2$ nhiễu). | **RRF** *(Cormack et al., SIGIR 2009)*, **Modular RAG** *(arXiv:2407.21059)* & **ViMedAQA** *(ACL SRW 2024, Noise $m \le 2$)* | `retriever.py` (`search_hybrid`) |
| **Reranking** | Rule-based Clinical Keyword Weighting + Cross-Encoder | $\psi(d) = \min\!\left(1, \frac{\sum w_p \cdot \mathbb{I}(p \in d)}{1.4 \ln(1 + |d|)}\right)$ dùng regex đếm từ khóa lâm sàng (*chống chỉ định, cơ chế, giảm liều, eGFR*) chuẩn hóa theo độ dài; kết hợp cùng `bge-reranker-v2-m3`. | Lấy cảm hứng từ **MedCoT-RAG** *(arXiv:2508.15849)* & **Modular RAG** *(Model-based Rerank)* | `reranker.py` (`compute_causal_relevance_score`, `CrossEncoderReranker`) |
| **Multi-turn & Inquiry** | Multi-turn Query Concatenation + OPQRST Clarification Check | Nối tối đa 2 lượt lời khai trước bằng `" \| "` khi retrieve; kiểm tra thiếu thông tin OPQRST (thời gian/mức độ) để gợi ý hỏi làm rõ 1–2 câu. | Lấy cảm hứng từ **MRD-RAG** *($H_{\text{patient}}$)* & **BODHI** *(MIT 2026)* | `pipeline.py`, `query_processor.py` *(UI Agent ở Future Work)* |
| **Post-Gen Verification** | Atomic Numeric & Dose Grounding | Đối chiếu mọi số liệu lâm sàng & liều dùng (tự quy đổi `g <-> mg`, chuẩn hóa dấu `,`/`.`) trong câu trả lời với `[1][2][3]` + Dược thư; gắn cảnh báo nếu phát hiện số ngoài nguồn. | **Atomic Fact Checking** *(2025)*, **RAGMed** *(MDPI AI 2025)* & **DoseBench** *(2026)* | `pipeline.py` (`verify_numeric_grounding`), `dose_verifier.py` (`verify_generated_doses`) |
| **Evaluation** | 2-Model Consistency + RAG-Triad + Bootstrap CI95 + McNemar's Test | Lọc benchmark bằng các họ model độc lập + Code Citation Gate; chấm **RAG-Triad**; tính **Bootstrap 95% CI** và kiểm định **McNemar** đối chứng 4 baseline. | **VietMed-MCQ** *(arXiv:2601.03792)* & **RAGMed** *(2025)* | `validate_benchmark_2model.py`, `test_retrieval.py`, `test_generation.py`, `evaluate_rag.py` |

---

## 3. Hệ thống Mô hình (Models) sử dụng & Cơ sở Paper

| Vai trò | Tên mô hình / Cấu hình | Nơi dùng | Cơ sở Paper & Lý do lựa chọn |
| :--- | :--- | :--- | :--- |
| **Primary Dense Embedding** | `BAAI/bge-m3` gốc (`bge_m3`, 1024-dim, max_seq=1024, L2 norm) | `vectorstore/bge_m3/` & `src/config.py` | **M3-Embedding** *(Chen et al., arXiv:2402.03216)*; thực nghiệm `stage1b_bge_m3_vs_ft_report.json` cho thấy bản gốc (`Recall@5 = 85.0%` Dense Only) vượt trội hơn `bge_m3_finetuned` cũ (`40.0%`). |
| **Baseline Embeddings** | `intfloat/multilingual-e5-base` (`e5_base`) & `bge_m3_finetuned` cũ *(chỉ giữ đối chứng)* | `src/config.py` | Dùng làm đối chứng Ablation Study. |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-v2-m3` | `src/retrieval/reranker.py` | **Modular RAG** *(Model-based Rerank)*; đạt Strict Recall@1 = **60.0%** *(63.2% trên 19 ca PDF)*, Recall@5 = **75.0%** *(78.9% trên 19 ca PDF)* trên kho 20.432 chunks. |
| **Local LLM Generator** | `Qwen/Qwen2.5-7B-Instruct` (Ollama `qwen2.5:7b`, Prompt-Grounded, không QLoRA) | `src/config.py` & `src/generation/generator.py` | **VietMed-MCQ** *(chứng minh họ `Qwen2.5` vượt trội trên y khoa tiếng Việt)*; bản 7B Prompt-Grounded giữ khả năng tổng quát hóa và đọc bảng Markdown ổn định. |
| **2-Model Validation (Offline Benchmark Audit)** | Model A (tạo đề): `gemini-3.5-flash-lite` (Google)<br>Model B (giải độc lập): `openai/gpt-oss-120b` / `20b` (Groq)<br>Judge (chấm đồng thuận): `qwen/qwen3.8-27b` / `gemini-3.5-flash` | `evaluation/validate_benchmark_2model.py` | **VietMed-MCQ** *(2-Model Consistency Filtering giữa các họ model độc lập: Google tạo đề $\rightarrow$ OpenAI giải độc lập $\rightarrow$ Alibaba Qwen/Google chấm đồng thuận)*. |

---

## 4. Cơ sở Khoa học & Ánh xạ từ các Bài báo (Papers)

| # | Bài báo / Nguồn tham khảo | Ý tưởng cốt lõi rút ra | Áp dụng cụ thể trong `healthtriage-vn` |
| :---: | :--- | :--- | :--- |
| **1** | **MedCoT-RAG** *(Wang et al., arXiv:2508.15849, 2025)* | Truy hồi thông thường chỉ khớp bề mặt; cần ưu tiên tài liệu chứa **mạch suy luận nhân-quả & điều kiện lâm sàng** ($\psi(d)$ chuẩn hóa theo $\log|d|$) và sinh lời giải thích có nhân-quả. | `compute_causal_relevance_score()` trong `reranker.py` + Causal-CoT prompt trong `prompt.py`. |
| **2** | **MRD-RAG** *(Sun et al., arXiv:2504.07724, 2025)* | Thu hẹp **Semantic Gap** giữa ngôn ngữ đời thường của bệnh nhân và phác đồ chuyên khoa; cộng dồn lịch sử $H_{\text{patient}}$ và gating câu xã giao. | `COLLOQUIAL_TO_CLINICAL_HINTS`, `CHITCHAT_ACK_REGEX` (`query_processor.py`), `build_multiturn_retrieval_query()` (`pipeline.py`). |
| **3** | **RAGMed** *(Patil et al., MDPI AI 06-00240, 2025)* | Đánh giá hệ thống RAG y khoa không chỉ bằng accuracy cuối mà bằng **RAG-Triad**: *Context Relevance*, *Groundedness (Faithfulness)*, *Answer Relevance*. | `_compute_rag_triad_offline()` trong `evaluation/test_generation.py`. |
| **4** | **VietMed-MCQ** *(Huynh et al., arXiv:2601.03792, 2026)* | **2-Model Consistency Filtering** + Evidence Grounding ($e \subseteq c_i$) + **Bootstrap 95% CI**; chứng minh họ `Qwen2.5` vượt trội trên y khoa tiếng Việt. | `validate_benchmark_2model.py`, `bootstrap_ci_95()` (`test_retrieval.py`), chọn `Qwen2.5-7B-Instruct`. |
| **5** | **ViMedAQA** *(ACL SRW 2024, 2024.acl-srw.31)* | Đo **Noise Robustness** theo số đoạn nhiễu $m \in \{0, 2, 4\}$; model nhỏ tiếng Việt suy giảm mạnh khi $m > 2$. | Khóa cứng `RAG_TOP_K=3` ($m \le 2$) và loader ViMedAQA trong `evaluation/external_benchmarks.py`. |
| **6** | **Modular RAG** *(Gao et al., arXiv:2407.21059, 2024)* | Tách hệ thống RAG thành các mô-đun LEGO (Routing, Hybrid Retrieval, Rerank, Evidence Gate, Verification). | Định hướng cấu trúc 3 trụ cột mô-đun độc lập (`query_processor`, `retriever`/`reranker`, `generator`/`dose_verifier`) và dễ thay thế từng thành phần khi Ablation. |
| **7** | **DoseBench** *(2026)* & **Drug Safety Agents** *(2026)* | LLM rất dễ bỏ sót **Double-Dosing** (nhiều biệt dược cùng hoạt chất) và sai liều mg/kg; cần bộ kiểm tra xác định. | `BRAND_TO_GENERIC_ALIASES`, phát hiện Double-Dosing (`query_processor.py`), `verify_generated_doses()` (`dose_verifier.py`). |
| **8** | **BODHI** *(MIT, 2026)* | *Humble AI*: khi câu hỏi triệu chứng mơ hồ, chủ động đặt 1–2 câu hỏi làm rõ thay vì đoán mò. | `_assess_opqrst_clarification_need()` (`query_processor.py`) & `MedicalClarificationAgent` (`clarifier.py`). |
| **9** | **MedGemma Bypass Study** *(2026)* & **Kauro** *(2026)* | Guardrail dựa vào prompt dễ bị vượt qua; bắt buộc có **Deterministic Guardrails** trước LLM + trích xuất cấu trúc an toàn. | Tầng 5 Cờ đỏ 115 + NegEx Scope + `evaluate_clinical_safety()` + `classify_esi_level()` chạy trước khi gọi LLM. |
| **10** | **DDInter**, **HL7 FHIR R4**, **ESI** *(tham chiếu chuẩn lâm sàng / VMEC-02)* | Phân độ cấp cứu chuẩn quốc tế **ESI 1–5** đo *Under-triage Rate*, bảng tương tác thuốc **DDInter Major**. | `DDINTER_MAJOR_INTERACTIONS` & `classify_esi_level()` (`clinical_safety.py`), `esi_triage_metrics` (`evaluate_rag.py`). |

---

## 5. Hướng Nghiên cứu Tiếp theo (Roadmap Đẩy Accuracy & Chứng minh Thực tế)

1. **Đã chốt Retriever trên Kho 20.432 Chunks Sạch (`stage1b_bge_m3_vs_ft_report.json`):**
   - `BAAI/bge-m3` gốc vượt trội hơn `bge_m3_finetuned` cũ; chốt `bge_m3` + trọng số RRF `0.65 / 0.35`.
   - Hướng nâng cấp theo **Modular RAG**: thử nghiệm **Small-to-Big Indexing** (embed đoạn 350 ký tự để tăng Dense Recall@1, trả về Parent Chunk 1.100 ký tự/bảng cho LLM) và **Adaptive Loop** (tự động `Query Rewrite` 1 vòng khi Evidence Gate báo điểm thấp).
2. **Mở rộng & Chuẩn hóa Benchmark (Angle A — Chuẩn Công bố):**
   - Dùng `generate_benchmark_candidates.py` + `validate_benchmark_2model.py` (2 họ model độc lập) chốt **150–200 ca Gold** + **50–100 ca Clinical Adversarial** (có chuyên gia y tế thẩm định nhãn chuẩn), chạy đối chứng **4 Baselines** (`Cloud LLM`, `Qwen2.5-7B`, `Vanilla RAG`, `HealthTriage Full`) và bộ ngoài **ViMedAQA** (300 ca, $m \in \{0, 2, 4\}$).
3. **Đánh giá Generation & Evidence Gate trên `Qwen2.5-7B-Instruct`:**
   - Hiệu chỉnh ngưỡng 2-tier của `evaluate_evidence_sufficiency` và chạy đánh giá tối thiểu 50–100 ca sinh văn bản (`RAG-Triad`, `Numeric Grounding`, `Dose Hallucination`).
4. **Expert Proof & User Proof (Future Work — Web UI / HITL):**
   - Nối `MedicalClarificationAgent` (quick-option buttons) vào Web UI, xuất kèm JSON chuẩn **HL7 FHIR R4** trong phiếu SOAP, che PII/PHI trước khi lưu SQLite, và bổ sung hàng đợi duyệt **HITL (Approve/Override ESI)** cho bác sĩ/dược sĩ tại `/admin`.
