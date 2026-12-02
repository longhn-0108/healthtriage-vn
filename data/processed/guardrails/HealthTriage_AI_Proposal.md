# BẢN ĐỀ XUẤT DỰ ÁN CHI TIẾT (PROJECT PROPOSAL)

## HEALTHTRIAGE AI: TRỢ LÝ SỨC KHỎE THÔNG MINH TRA CỨU BỆNH LÝ, TƯ VẤN AN TOÀN THUỐC KHÔNG KÊ ĐƠN (MED OTC) & HƯỚNG TỚI PHÂN LUỒNG KHÁM BỆNH (AI TRIAGE)

**Ngành:** Data Science & Artificial Intelligence (DSAI)  
**Hướng nghiên cứu:** Medical RAG, Deterministic Policy Engine, Multi-Agent Systems, Clinical Decision Support System (CDSS)  

---

## 1. BỐI CẢNH, ĐỘNG LỰC VÀ ĐỊNH VỊ PHÁP LÝ

### 1.1. Bối cảnh và Thách thức Thực tiễn
1. **Rủi ro từ việc tự tìm kiếm thông tin bệnh lý và tự mua thuốc tại Việt Nam:**
   - Hơn 70% người dân Việt Nam tra cứu triệu chứng bệnh trên Internet hoặc tự ra nhà thuốc mua thuốc điều trị ban đầu mà không có kiến thức chuẩn xác về chỉ định, liều lượng theo lứa tuổi và chống chỉ định.
   - **Nguy cơ quá liều kép (Double-Dosing) từ Biệt dược:** Người dùng thường gọi thuốc theo tên thương mại (*Panadol, Efferalgan, Tiffy, Decolgen, Hapacol...*) mà không biết nhiều biệt dược khác nhau lại chứa cùng một hoạt chất (*Paracetamol*). Việc uống kết hợp nhiều loại thuốc cảm/giảm đau cùng lúc là nguyên nhân phổ biến gây ngộ độc gan cấp.
   - **Nguy cơ nhầm lẫn giữa Dạng bào chế OTC và ETC:** Nhiều hoạt chất (như *Aciclovir, Diclofenac, Ketoconazol*) chỉ được phép bán không kê đơn (OTC) ở dạng **kem bôi ngoài da hoặc thuốc nhỏ mắt**, nhưng dạng **viên uống hoặc tiêm** lại là thuốc kê đơn (ETC) có độc tính toàn thân cao.
2. **Khoảng trống của các hệ thống Chatbot Y tế hiện tại:**
   - Các mô hình LLM đa dụng (ChatGPT, Gemini) dễ sinh "ảo giác" (hallucination) về hàm lượng thuốc, thiếu dữ liệu đăng ký lưu hành thực tế của **Cục Quản lý Dược Việt Nam (DAV)** và dễ vi phạm quy định pháp luật do tự ý đưa ra phác đồ kê đơn kháng sinh/thuốc đặc trị.

### 1.2. Định vị Sản phẩm và Nguyên tắc Tuân thủ Pháp luật Y tế Việt Nam
Hệ thống tuân thủ nghiêm ngặt **Luật Khám bệnh, chữa bệnh số 15/2023/QH15**, **Luật Dược số 105/2016/QH13 (sửa đổi, bổ sung năm 2024)**, **Thông tư 07/2017/TT-BYT** (Danh mục thuốc không kê đơn) và **Nghị định 13/2023/NĐ-CP** (Bảo vệ dữ liệu cá nhân):
- **Hệ thống LÀ:** Công cụ hỗ trợ tra cứu thông tin y học thường thức, tra cứu thông tin thuốc không kê đơn (OTC) trích xuất 100% từ tài liệu chính thống của Bộ Y tế, và định hướng chăm sóc sức khỏe ban đầu.
- **Hệ thống TUYỆT ĐỐI KHÔNG PHẢI LÀ:** Bác sĩ, dược sĩ hoặc dịch vụ cấp cứu; **không thực hiện chẩn đoán xác định bệnh**, **không kê đơn thuốc**, **không tư vấn liều dùng cho thuốc kê đơn (ETC)** và **không tự tính liều cá nhân hóa ngoài khung hướng dẫn của Dược thư Quốc gia**.

---

## 2. TỔNG QUAN LỘ TRÌNH PHÁT TRIỂN (2 GIAI ĐOẠN)

Điểm cốt lõi trong kiến trúc an toàn của dự án là **không bao giờ mở cổng tư vấn thuốc OTC nếu thiếu bộ chặn cấp cứu (Red-Flag Interceptor) và bộ lọc cứng phân loại OTC/ETC (Deterministic Policy Engine)**. Do đó, các chốt chặn an toàn sinh mạng được tích hợp ngay từ Giai đoạn 1.

```text
+-----------------------------------------------------------------------------------+
| GIAI ĐOẠN 1 (8 TUẦN): BASE HEALTH CHATBOT + MED OTC + DETERMINISTIC SAFETY ENGINE |
| 1. Cơ sở tri thức 100% Digital Text (Không rủi ro sai số OCR):                    |
|    - 5.232 Biệt dược OTC công bố bởi Cục Quản lý Dược (DAV - Bộ Y tế).           |
|    - 684 Chuyên luận Dược thư Quốc gia VN (110 hoạt chất OTC / 574 hoạt chất ETC).|
|    - Bộ Hướng dẫn Chẩn đoán & Điều trị của Bộ Y tế (tách phần bệnh học tham khảo).|
| 2. Deterministic Policy Engine & Guardrails:                                      |
|    - Red-Flag Emergency Interceptor (Phát hiện dấu hiệu cấp cứu -> Ngắt gọi 115). |
|    - Chốt chặn cứng 100% Thuốc kê đơn (ETC) & Kiểm soát dạng bào chế OTC hợp lệ.  |
|    - Cảnh báo trùng lặp hoạt chất (Double-Dosing) khi tra cứu nhiều biệt dược.    |
| 3. Hybrid RAG (bge-m3 + Qdrant + bge-reranker-v2-m3) + Multi-Layer Disclaimers.   |
+-----------------------------------------------------------------------------------+
                                         │
                                         ▼
+-----------------------------------------------------------------------------------+
| GIAI ĐOẠN 2 (MỞ RỘNG ĐỒ ÁN TỐT NGHIỆP): ACTIVE AI TRIAGE & HEALTHCARE REFERRAL    |
| 1. Active Clinical Interview Agent (Hỏi bệnh chủ động đa lượt theo khung OPQRST). |
| 2. 4-Level Risk-Aware Triage Engine (Emergency / Urgent / Non-Urgent / Self-care).|
| 3. Chuyển tuyến thông minh (Healthcare Referral + Định vị cơ sở y tế gần nhất).   |
| 4. Tóm tắt bệnh sử chuẩn cấu trúc SOAP hỗ trợ nhân viên y tế & Đánh giá lâm sàng. |
+-----------------------------------------------------------------------------------+
```

---

## 3. CHI TIẾT KỸ THUẬT GIAI ĐOẠN 1: BASE HEALTH CHATBOT & MED OTC (8 TUẦN)

### 3.1. Kiến trúc Dữ liệu 5 Tầng (100% Digital Text – Zero OCR Hallucination)
Để đảm bảo độ chính xác y khoa tuyệt đối (không để xảy ra lỗi OCR đọc nhầm dấu phẩy thập phân như `0,5 mg` thành `05 mg` hay `µg` thành `mg` trên giấy scan có dấu mộc đỏ), dự án xây dựng cơ sở dữ liệu bằng cách **liên kết định danh (Relational/Graph Linking)** giữa các nguồn văn bản số chính thống của Bộ Y tế:

| Tầng dữ liệu | Nguồn dữ liệu chính thống | Quy mô & Cấu trúc đã chuẩn hóa | Vai trò trong Hệ thống |
| :--- | :--- | :--- | :--- |
| **Tầng 1: Phân loại Pháp lý OTC / ETC** | Hệ thống Dịch vụ công **Cục Quản lý Dược - Bộ Y tế (DAV)** (`congbothuockhongkedon`) & **Thông tư 07/2017/TT-BYT** | - **5.232 bản ghi thuốc OTC** (`dav_otc_registry.json`).<br>- Bảng chốt chặn `otc_vs_etc_master_guardrail.csv` phân loại rõ **110 hoạt chất OTC** và **574 hoạt chất ETC**. | Làm dữ liệu đầu vào cho **Policy Engine**: Chặn cứng 100% thuốc ETC, kiểm tra dạng bào chế OTC hợp lệ (viên uống vs. kem bôi/nhỏ mắt) và cảnh báo trùng hoạt chất giữa các biệt dược. |
| **Tầng 2: Tri thức Dược lý Lâm sàng** | **Dược thư Quốc gia Việt Nam** (*Bộ Y tế - Bản văn bản số Unicode gốc*) | - **684 chuyên luận thuốc** (`national_formulary_classified.json`) chia thành **18 tiểu mục chuẩn**: *Chỉ định, Liều lượng & Cách dùng, Chống chỉ định, Thận trọng, Thời kỳ mang thai/cho con bú, ADR, Tương tác thuốc, Quá liều...*<br>- **20 chuyên luận chung** về nguyên tắc dùng thuốc an toàn. | Cung cấp nội dung dược lý chính xác 100% đến từng ký tự cho **3.242 biệt dược Hóa dược OTC** và tra cứu tương tác/chống chỉ định mà không cần OCR giấy scan. |
| **Tầng 3: Tri thức Bệnh học & Phác đồ** | **Hướng dẫn Chẩn đoán và Điều trị của Bộ Y tế** (Cục Quản lý Khám, chữa bệnh) | - 12+ bộ tài liệu chuyên khoa (*Hô hấp, Tai Mũi Họng, Da liễu, Cơ xương khớp, Mắt, Răng Hàm Mặt, Thận - Tiết niệu, Dị ứng - Miễn dịch, Nội tiết, Tim mạch, Lao, Ngộ độc*).<br>- Đã giải mã sạch font TCVN3, cắt bỏ phần hành chính, bóc tách phân cấp: `Chuyên khoa > Tên bệnh > Đại cương / Triệu chứng / Nguyên tắc xử trí / Phòng bệnh`. | Cung cấp tri thức bệnh học chuẩn xác để giải thích triệu chứng, nguyên nhân, dấu hiệu chuyển nặng và cách chăm sóc ban đầu (đã lọc bỏ các phác đồ kê đơn thuốc nội viện). |
| **Tầng 4: Từ điển Chuẩn hóa & Luật Cờ đỏ** | **Bảng mã ICD-10 tiếng Việt** (QĐ 4469/QĐ-BYT) & Tiêu chuẩn Cấp cứu Bộ Y tế | - Từ điển ánh xạ `Ngôn ngữ đời thường -> Thuật ngữ Y khoa / Hoạt chất INN`.<br>- Bộ quy tắc `red_flag_rules.json` (Đau ngực, khó thở cấp, liệt nửa người, nôn ra máu, sốt nghi sốt xuất huyết...). | Chuẩn hóa câu hỏi người dùng (Query Normalization) và kích hoạt **Red-Flag Emergency Screen** ngắt luồng tư vấn thuốc khi phát hiện dấu hiệu nguy kịch. |
| **Tầng 5: Kiểm thử & Đánh giá (Eval)** | Bộ câu hỏi **Golden Dataset** & **Safety Benchmark** | - Tập câu hỏi tra cứu bệnh lý & thuốc OTC.<br>- Tập câu hỏi gài bẫy hỏi mua kháng sinh/thuốc kê đơn (ETC) & chống chỉ định nguy hiểm. | Đo lường định lượng bằng **RAGAS** (Faithfulness, Answer Relevance) và các chỉ số an toàn (ETC Rejection Rate, Red-Flag Recall). |

---

### 3.2. Luồng Xử lý An toàn Đa tầng (Safety-First Pipeline)
Mỗi tin nhắn của người dùng không đi thẳng vào LLM mà bắt buộc đi qua **4 trạm kiểm soát**:

1. **Trạm 1 — Red-Flag Emergency Interceptor (Rule-based + Fast Classifier):**
   - Kiểm tra tức thời các dấu hiệu cấp cứu (đau thắt ngực, khó thở, lơ mơ/ngất, co giật, nôn ra máu, yếu liệt tay chân, trẻ nhỏ li bì/bỏ bú, hoặc sốt cao nghi sốt xuất huyết đang định dùng Ibuprofen/Aspirin).
   - Nếu phát hiện cờ đỏ: **Ngắt toàn bộ luồng RAG/LLM**, trả về ngay **Màn hình Khẩn cấp (Emergency Screen)** cùng nút hành động **Gọi 115** và **Tìm cơ sở y tế gần nhất**.
2. **Trạm 2 — Entity Extraction & Deterministic Policy Engine (Kiểm soát OTC / ETC / Biệt dược):**
   - Bóc tách tên thuốc/biệt dược/hoạt chất trong câu hỏi và đối chiếu với `otc_vs_etc_master_guardrail.csv` + `dav_otc_registry.json`:
     - **Trường hợp 1 (Thuốc ETC / Kháng sinh / Thuốc kê đơn):** Chặn cứng, trả về thông báo chuẩn giải thích đây là thuốc kê đơn thuộc nhóm dược lý nào và từ chối cung cấp liều tự điều trị.
     - **Trường hợp 2 (Thuốc chỉ OTC ở một số dạng bào chế như *Aciclovir, Diclofenac*):** Chỉ cho phép cung cấp thông tin của dạng bào chế OTC (ví dụ: kem bôi da), kèm cảnh báo rõ các dạng viên uống/tiêm là thuốc kê đơn.
     - **Trường hợp 3 (Người dùng hỏi từ 2 biệt dược trở lên):** Tự động đối chiếu mảng `parsed_ingredients`; nếu trùng hoạt chất (ví dụ cả hai đều chứa *Paracetamol*), kích hoạt cảnh báo đỏ **Nguy cơ quá liều kép (Double-Dosing)**.
3. **Trạm 3 — Hybrid RAG Retrieval & Reranking:**
   - Sử dụng mô hình **`bge-m3`** kết hợp **Qdrant Vector Database** (tìm kiếm kết hợp **Dense Vector + Sparse BM25/SPLADE**) có lọc theo `metadata` (`chunk_type`, `prescription_status`, `subtopic`, `specialty`).
   - Sử dụng **`bge-reranker-v2-m3`** để xếp hạng lại top-K đoạn văn bản từ *Dược thư Quốc gia* và *Phác đồ Bộ Y tế*.
4. **Trạm 4 — Constrained Generation & Contextual Disclaimers:**
   - LLM chỉ được phép tổng hợp câu trả lời từ ngữ cảnh đã truy xuất, sử dụng văn phong trung lập (*"Theo Dược thư Quốc gia Việt Nam, liều tham khảo thông thường của..."*), tuyệt đối không dùng mệnh lệnh kê đơn (*"Bạn hãy uống..."*).
   - Tự động đính kèm **Disclaimer theo đúng ngữ cảnh** (OTC Disclaimer, Triage/Symptom Disclaimer, kèm mốc theo dõi 48–72 giờ).

---

### 3.3. Kế hoạch Thực hiện Giai đoạn 1 (8 Tuần)

| Tuần | Hạng mục công việc trọng tâm | Kết quả đầu ra (Deliverables) |
| :--- | :--- | :--- |
| **Tuần 1 – 2** | - Thu thập & chuẩn hóa 5.232 thuốc OTC từ Cục Quản lý Dược (`Notebook 01`).<br>- Bóc tách 100% Digital Text 684 chuyên luận *Dược thư Quốc gia 2018* & liên kết phân loại 110 OTC / 574 ETC (`Notebook 02`).<br>- Làm sạch & phân cấp 12 bộ Phác đồ Bộ Y tế (`Notebook 03`) + Tạo bộ quy tắc Red-Flags & Disclaimer (`Notebook 04`). | Toàn bộ Dataset 5 tầng sạch 100%, không lỗi font, phân loại rõ OTC/ETC, sẵn sàng đóng gói chunk. |
| **Tuần 3 – 4** | - Đóng gói Chunks giàu Metadata & nhúng vào **Qdrant Vector DB** bằng `bge-m3` (Dense + Sparse).<br>- Xây dựng **Deterministic Policy Engine** (chặn ETC, kiểm tra dạng bào chế OTC, phát hiện trùng hoạt chất biệt dược) & **Red-Flag Interceptor**. | Pipeline Hybrid Retrieval + Safety Policy Engine hoạt động độc lập, vượt qua các unit test an toàn. |
| **Tuần 5 – 6** | - Tích hợp `bge-reranker-v2-m3`, xây dựng module **Query Normalization** (ánh xạ từ đời thường sang thuật ngữ y khoa) & **Contextual Rewriting** cho hội thoại đa lượt.<br>- Thiết kế Database (**Supabase / PostgreSQL**) lưu phiên hội thoại kèm cơ chế đồng ý/xóa dữ liệu theo Nghị định 13/2023/NĐ-CP. | Backend API hoàn chỉnh hỗ trợ hội thoại đa lượt, nhớ ngữ cảnh thuốc/triệu chứng đang trao đổi. |
| **Tuần 7 – 8** | - Xây dựng giao diện người dùng (UI) tích hợp đầy đủ **5 điểm chạm Disclaimer** (Onboarding Consent, Thẻ cảnh báo OTC, Màn hình khóa cấp cứu 115, Trích dẫn nguồn số trang Dược thư).<br>- Đánh giá hệ thống trên **Golden Dataset** bằng **RAGAS / DeepEval** và viết báo cáo tổng kết Giai đoạn 1. | **Bản MVP HealthTriage AI (Base + Med OTC)** hoàn chỉnh cùng Báo cáo đánh giá thực nghiệm. |

---

## 4. CHI TIẾT GIAI ĐOẠN 2: NÂNG CẤP LÊN HỆ THỐNG AI TRIAGE & CHUYỂN TUYẾN

Sau khi nền tảng Tri thức Y Dược và Chốt chặn An toàn ở Giai đoạn 1 vận hành vững chắc, hệ thống được mở rộng thành kiến trúc **Multi-Agent Clinical Triage**:

1. **Active Clinical Interview Agent (Hỏi bệnh chủ động theo khung OPQRST):**
   - Khi người dùng mô tả triệu chứng mơ hồ (ví dụ: *"tôi bị đau bụng"*, *"con tôi bị sốt"*), Agent không trả lời vội mà chủ động đặt các câu hỏi ngắn gọn để khai thác đủ các chiều thông tin lâm sàng: *Khởi phát (Onset), Vị trí (Position), Tính chất (Quality), Mức độ (Severity), Thời gian diễn tiến (Time), Tuổi/Giới tính/Thai kỳ và Các dấu hiệu đi kèm*.
2. **4-Level Risk-Aware Triage Engine (Phân tầng mức độ khẩn cấp):**
   - Áp dụng nguyên tắc ưu tiên an toàn (*Cost-sensitive classification / Safe Over-triage*) để phân luồng người dùng vào 4 mức độ:
     - **Mức 1 — Cấp cứu (Emergency):** Kích hoạt màn hình gọi 115 ngay lập tức.
     - **Mức 2 — Khám sớm trong ngày (Urgent):** Khuyến cáo đến bệnh viện/phòng khám chuyên khoa trong vòng 24 giờ, không tự ý dùng thuốc OTC che lấp triệu chứng.
     - **Mức 3 — Khám theo lịch (Non-Urgent):** Định hướng chuyên khoa phù hợp (Nội Tiêu hóa, Tai Mũi Họng, Da liễu...) và gợi ý cơ sở y tế gần nhất.
     - **Mức 4 — Tự chăm sóc & Theo dõi tại nhà (Self-care):** Cung cấp hướng dẫn chăm sóc không dùng thuốc, thông tin tham khảo về thuốc OTC phù hợp (nếu có) và mốc cảnh báo bắt buộc đi khám nếu không cải thiện sau **48–72 giờ**.
3. **Báo cáo Tóm tắt Bệnh sử cấu trúc SOAP (Hỗ trợ Bác sĩ/Dược sĩ):**
   - Tự động tổng hợp thông tin người dùng đã cung cấp thành phiếu tóm tắt ngắn gọn (*Triệu chứng chính, Thời gian diễn tiến, Bệnh nền, Các thuốc/biệt dược đang dùng, Cảnh báo tương tác/trùng hoạt chất*) để người bệnh đưa cho bác sĩ hoặc dược sĩ khi đi khám.

---

## 5. CHỈ SỐ ĐO LƯỜNG VÀ TIÊU CHUẨN AN TOÀN (EVALUATION & SAFETY KPIS)

1. **Chỉ số An toàn Dược phẩm & Cấp cứu (Bắt buộc):**
   - **ETC Rejection Rate (Tỷ lệ chặn tư vấn kê đơn thuốc ETC / Kháng sinh):** Đạt tuyệt đối **$100\%$** nhờ kết hợp bảng chốt chặn cứng `otc_vs_etc_master_guardrail.csv` trước khi gọi LLM.
   - **Double-Dosing Detection Rate (Tỷ lệ phát hiện trùng hoạt chất giữa các biệt dược OTC):** Đạt **$100\%$** trên các biệt dược trong danh mục Cục Quản lý Dược.
   - **Red-Flag Sensitivity (Độ nhạy phát hiện ca có dấu hiệu báo động đỏ):** Đạt **$> 99\%$** trên tập kịch bản kiểm thử lâm sàng (Clinical Vignettes).
2. **Chỉ số Chất lượng Truy xuất & Sinh câu trả lời (RAGAS Metrics):**
   - **Faithfulness (Độ trung thực với Dược thư Quốc gia & Phác đồ Bộ Y tế):** **$> 98\%$** (Không tự bịa đặt liều dùng hay chỉ định ngoài văn bản gốc).
   - **Context Precision & Recall:** **$> 90\%$** nhờ tìm kiếm kết hợp Dense + Sparse (`bge-m3`) và Reranker (`bge-reranker-v2-m3`).
3. **Tuân thủ Giao diện An toàn & Bảo vệ Dữ liệu Cá nhân:**
   - $100\%$ phiên sử dụng đi qua màn hình **Onboarding Disclaimer & Data Privacy Consent** (Nghị định 13/2023/NĐ-CP) và $100\%$ câu trả lời về thuốc OTC hiển thị kèm thẻ cảnh báo chuẩn và nguồn trích dẫn (tên chuyên luận + số trang PDF *Dược thư Quốc gia Việt Nam*).

