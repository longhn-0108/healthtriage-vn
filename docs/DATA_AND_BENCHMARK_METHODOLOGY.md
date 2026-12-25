# Quy trình Dữ liệu, Làm sạch Kho Tri thức & Kiểm định Benchmark

Tài liệu này mô tả chi tiết vòng đời dữ liệu từ tài liệu thô Bộ Y tế đến khi tạo VectorStore, tập SFT và bộ Benchmark kiểm định trong `healthtriage-vn`.

---

## 1. Kho Dữ liệu Gốc 5 Tầng (Đã kiểm định & Làm sạch)

| Tầng | Nguồn chính thống | Quy mô hiện tại | Vị trí & Ghi chú kiểm định |
| :---: | :--- | :---: | :--- |
| **Tầng 1** | Danh mục Thuốc Không Kê Đơn (OTC) — Cục Quản lý Dược (Thông tư 07/2017/TT-BYT) | **5.210** thuốc hợp lệ | `data/raw/dav_otc/` (đã loại 22 bản ghi hết hiệu lực `is_da_rut_sdk=True`). |
| **Tầng 2** | Dược thư Quốc gia Việt Nam 2018 | **684** chuyên luận (**591 ETC**, **93 OTC**) | `data/chunks/tier2_formulary_monographs.json` (0 lỗi PUA, khóa đường dùng ngoài cho 5 hoạt chất ranh giới). |
| **Tầng 3** | Phác đồ Bộ Y tế (gồm các bản cập nhật 2024–2026), Giáo trình ĐH Y Hà Nội / Huế & 8 tài liệu Home Care | **66 PDF + 8 Home Care** $\rightarrow$ **20.432 chunks** (**1.791 bảng Markdown**) | `data/chunks/tier3_clinical_knowledge_chunks.json`, thống kê tại `data/processed/tier3_build_stats.json`, sổ nguồn tại `data/raw/source_registry.csv`. |
| **Tầng 4** | Ngân hàng Hỏi bệnh OPQRST & Ma trận Chuyên khoa | **14** nhóm triệu chứng | `data/processed/triage/`. |
| **Tầng 5** | Quy tắc Cờ đỏ Cấp cứu 115 kèm NegEx Scope | **10** nhóm cấp cứu | `data/processed/guardrails/`. |

---

## 2. Pipeline Làm sạch & Chunking (`main.py --mode ingest`)

Toàn bộ quy trình xử lý PDF nằm tại `src/ingestion/` (`cleaner.py`, `loader.py`, `chunker.py`):

1. **Giải mã Font cũ & Ký tự Y khoa (`cleaner.py`):**
   - Chuyển TCVN3 (`.VnTime`, `.VnTimeH`), 48 ký tự PUA Symbol/Wingdings ($\ge, \le, \mu, \to$), lỗi font `Õ/Ò` (`PHÕNG -> PHÒNG`) về Unicode NFC chuẩn.
   - Khử toàn bộ ký tự điều khiển rác `\x00-\x1f` (chuyển `\x0e`, `\x10` thành gạch đầu dòng `"- "`).
2. **Xóa Watermark Ký số & Tách Bảng Markdown (`loader.py`):**
   - `strip_rotated_watermarks_in_memory(page)` xóa text xoay dọc và chữ ký số Cục KCB (`*.kcb_*`, `syt_*_vt_*`) **trước khi** tách bảng (giữ nguyên đường kẻ bảng `graphics=0`).
   - Trích xuất bảng y khoa bằng `page.find_tables()` (có fast-path bỏ qua trang không có vector nét vẽ) sang định dạng Markdown chuẩn kèm loại trừ bbox trùng lặp với text thường.
3. **Semantic Chunking & Khử Trùng lặp (`chunker.py`):**
   - Gom đoạn 400–1.100 ký tự, bảo toàn nguyên vẹn header bảng Markdown nếu bảng dài, thêm **overlap ~120 ký tự** tại biên câu.
   - Gắn nhãn an toàn `prescription_regimen_restricted` cho các chunk phác đồ nội viện (lọc bỏ khi phục vụ người dân trên Web UI).
   - Khử trùng lặp toàn cục bằng MD5 văn bản chuẩn hóa và kiểm tra `remaining_control_char_chunks == 0`, `remaining_kcb_watermark_chunks == 0` *(hiện `tier3_build_stats.json` ghi nhận 1 file cần rà thêm là `292_QD-BYT_Tay_chan_mieng_2024.pdf` mới tách được 1 chunk)*.

---

## 3. Bộ Đánh giá & Kiểm định Chống Rò rỉ Dữ liệu (Zero-Leakage Evaluation)

### A. Bộ Benchmark Nội bộ & Kiểm định 2-Model
- **Safety & Patient/OTC Benchmark (`data/benchmark/patient_otc_benchmark.json`):** 28 ca thực tế kiểm thử Double-Dosing, DDInter Major, NegEx phức tạp, Tiếng Việt không dấu, Chống chỉ định thai kỳ/bệnh nền, Mâu thuẫn ngữ cảnh, BODHI OPQRST, Gating và phân độ **ESI 1–5** (*Under-triage / Over-triage Rate*).
- **Retrieval Benchmark (`data/benchmark/model.json`):** 20 ca lâm sàng có `verbatim_supporting_quote`, hỗ trợ `SUPERSEDED_FILE_MAP` (ánh xạ 6 phác đồ 2014–2017 cũ sang bản 2020–2026 mới) và Bootstrap 95% CI.
- **Mở rộng 100–360 ca Phân tầng 9 Cụm Chuyên khoa (`evaluation/generate_benchmark_candidates.py` & `validate_benchmark_2model.py`):**
  1. Lấy mẫu phân tầng 9 cụm chuyên khoa, loại 100% chunk đã dùng trong SFT.
  2. **Model A** (Gemini) sinh câu hỏi & đáp án; **Model B** (họ khác, vd `openai/gpt-oss-120b`) giải độc lập không thấy đáp án A + trích `verbatim_evidence`; **Judge** đối chiếu đồng thuận.
  3. **Code Citation Gate (`verify_citation_and_numbers`):** Kiểm tra xác định 100% `verbatim_evidence` tồn tại trong chunk gốc và 0 số liệu bịa (`ungrounded_numbers == []`) trước khi cấp nhãn `VERIFIED_GOLD` (`clinical_retrieval_gold.json`) và tách riêng file CSV theo chuyên khoa cho Expert Proof.

### B. Bộ Benchmark Độc lập Ngoài Hệ thống (`evaluation/external_benchmarks.py`)
- **ViMedAQA (Ưu tiên chính cho Paper):** Đo khả năng chịu nhiễu retrieval khi thêm $m \in \{0, 2, 4\}$ đoạn nhiễu trên 300 ca tiếng Việt.
- **VM14K & DDXPlus (Tùy chọn mở rộng / Future Work):** Bộ loader đã chuẩn bị sẵn cho đánh giá đa chuyên khoa và hỏi làm rõ đa lượt (`MedicalClarificationAgent`).

---

## 4. Ghi chú về Nhánh Sinh Văn bản (Không dùng QLoRA SFT)

> **Quyết định kỹ thuật:** Theo [docs/SPEC.md](SPEC.md) và [docs/PROPOSAL.md](PROPOSAL.md), nhánh chính của hệ thống sử dụng **`Qwen2.5-7B-Instruct` (Prompt-Grounded, không fine-tune QLoRA)** để bảo toàn khả năng tổng quát hóa và đọc bảng Markdown ổn định. Nhánh sinh dữ liệu SFT/QLoRA 3B trước đây đã được loại bỏ khỏi phạm vi thực nghiệm chính để giữ kiến trúc tinh gọn và tập trung vào đóng góp cốt lõi (*Safety-First Deterministic Guardrails + Grounded Medical RAG*).
