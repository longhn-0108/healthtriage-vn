# HealthTriage AI (`healthtriage-vn`) — Quy chuẩn Kỹ thuật & Nghiên cứu

## 1. Phạm vi & Nguồn chân lý duy nhất (Single Source of Truth)
- Mọi thay đổi về kiến trúc, mô hình, tham số và thực nghiệm phải nhất quán tuyệt đối với [docs/SPEC.md](docs/SPEC.md) và [docs/PROPOSAL.md](docs/PROPOSAL.md).
- Định vị cố định của dự án: **Safety-First Neuro-Symbolic Clinical Triage & Grounded Medical RAG** cho tiếng Việt (`BAAI/bge-m3` + `BM25Okapi` RRF `0.65/0.35`, `Qwen2.5-7B-Instruct` Prompt-Grounded).
- Không tự ý bổ sung tính năng, mô-đun hoặc nhánh mô hình nằm ngoài phạm vi đã khóa trong `docs/SPEC.md`.

## 2. Nguyên tắc Chỉnh sửa Tại chỗ (Edit-in-Place)
- Khi khắc phục lỗi hoặc nâng cấp chức năng, thực hiện chỉnh sửa trực tiếp trên tệp nguồn hiện có; không tạo thêm tệp tạm hoặc phiên bản trùng lặp (`fix_*.py`, `v2_*.py`, `rebuild_*.py`).
- Mọi điểm thực thi mới phải được hợp nhất vào `main.py` hoặc mô-đun lõi tương ứng (`src/`, `evaluation/`, `app/`).
- Chỉ tạo tệp mới khi có yêu cầu tường minh từ người dùng hoặc khi bổ sung một mô-đun chức năng hoàn toàn độc lập chưa từng tồn tại.

## 3. Bất biến An toàn Y khoa (Safety-First Invariants)
- Các quyết định an toàn sinh mạng (Cờ đỏ cấp cứu 115, phân tích phủ định NegEx Scope, phân độ **ESI 1–5**, chặn thuốc kê đơn **ETC**, phát hiện quá liều kép **Double-Dosing**, tương tác nặng **DDInter Major**) phải được thực thi xác định trước giai đoạn sinh văn bản; không chuyển giao các quyết định này cho xác suất của LLM.
- Không nới lỏng bộ kiểm chứng hậu sinh (`verify_numeric_grounding`, `verify_generated_doses`) hoặc cổng kiểm soát bằng chứng (`evaluate_evidence_sufficiency`).

## 4. Trung thực Khoa học (Scientific Integrity)
- Gọi đúng bản chất kỹ thuật của từng thành phần trong mã nguồn và tài liệu; không gán nhãn thuật toán từ các công trình học thuật cho các luật hoặc biểu thức chính quy đơn giản.
- Mọi chỉ số đánh giá (Recall@K, MRR@5, Under-triage, Over-triage, CI 95%, p-value) và tài liệu tham khảo (DOI/arXiv) phải được trích xuất từ kết quả thực nghiệm và nguồn đã xác minh; tuyệt đối không ước lượng hoặc suy diễn số liệu.

## 5. Quy chuẩn Báo cáo Sau Chỉnh sửa
Sau mỗi thay đổi mã nguồn hoặc cấu hình, trình bày ngắn gọn và đầy đủ 3 nội dung:
1. **Nguyên nhân gốc:** Xác định chính xác tệp, hàm và cơ chế phát sinh lỗi.
2. **Nội dung chỉnh sửa:** Liệt kê cụ thể các tệp và thay đổi đã áp dụng.
3. **Tính triệt để của giải pháp:** Giải thích lý do phương án này xử lý tận gốc vấn đề và không làm suy giảm các kiểm thử hiện có.
