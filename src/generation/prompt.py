import os
import json
from typing import List, Dict, Any

from src.config import SYSTEM_PROMPTS_JSON, DISCLAIMERS_JSON


class PromptBuilder:
    """
    Quản lý System Prompts, Quy chuẩn Ngôn ngữ 'Thuật ngữ chuyên ngành (Giải thích phổ thông chuẩn)'
    và các mẫu Disclaimer đa điểm chạm của HealthTriage AI.
    """

    def __init__(self):
        self.prompts_cfg = self._load_json(SYSTEM_PROMPTS_JSON, {})
        self.disclaimers_cfg = self._load_json(DISCLAIMERS_JSON, {})

    @staticmethod
    def _load_json(path, default_val):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return default_val

    def format_emergency_115_response(self, red_flag_info: Dict[str, Any]) -> str:
        """Định dạng phản hồi khẩn cấp Tầng 5 (Không qua LLM để đảm bảo độ trễ 0ms và chính xác 100%)."""
        signs = "\n".join(f"  - {s}" for s in red_flag_info.get("standard_signs_display", []))
        return (
            "🚨 **[CẢNH BÁO CẤP CỨU Y KHOA — GỌI 115 NGAY]**\n\n"
            f"**Nhóm nguy cơ phát hiện:** {red_flag_info.get('clinical_name', '')}\n\n"
            f"**Dấu hiệu Cờ đỏ ghi nhận:**\n{signs}\n\n"
            f"**Hành động khẩn cấp bắt buộc:**\n{red_flag_info.get('immediate_action_vi', '')}\n\n"
            "⚠️ *Lưu ý an toàn: Hệ thống đã tự động khóa mọi gợi ý thuốc không kê đơn (OTC). "
            "Ứng dụng không thay thế dịch vụ cấp cứu y khoa.*"
        )

    def build_rag_messages(
        self,
        user_query: str,
        query_analysis: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
        mode: str = "phase1_medical_and_otc_assistant",
    ) -> List[Dict[str, str]]:
        """Tạo danh sách messages [system, user] chuẩn ChatML cho Qwen2.5-3B-Instruct."""
        sys_prompt = (
            "Bạn là HealthTriage AI — trợ lý thông tin sức khỏe chuẩn Bộ Y tế Việt Nam.\n"
            "QUY TẮC TUYỆT ĐỐI:\n"
            "0. LUÔN TRẢ LỜI 100% BẰNG TIẾNG VIỆT CHUẨN. TUYỆT ĐỐI KHÔNG dùng bất kỳ ký tự chữ Hán/tiếng Trung nào.\n"
            "1. KHÔNG BAO GIỜ tự thêm triệu chứng mà người bệnh không nhắc tới.\n"
            "2. KHÔNG lặp lại câu hỏi, KHÔNG in lại nhãn kỹ thuật ('TẦNG 1', 'TẦNG 2', 'TÀI LIỆU BỘ Y TẾ').\n"
            "3. CHỈ dùng thông tin trong [Nguồn tham khảo] hoặc [Dược thư Quốc gia] liên quan trực tiếp đến đúng bệnh/tình trạng người bệnh hỏi. BỎ QUA hoàn toàn chi tiết của bệnh khác hoặc đối tượng khác (ví dụ: KHÔNG lấy liều trẻ em tính theo mg/kg áp cho người lớn; KHÔNG nhắc tới rung nhĩ, thuốc chống đông, hậu sản, da liễu nếu người bệnh không hỏi).\n"
            "4. Nếu nguồn chưa đủ để trả lời trực tiếp, hãy dựa vào Dược thư Quốc gia (nếu có) và hướng dẫn chăm sóc an toàn chuẩn y khoa rồi khuyên đi khám.\n"
            "5. Giữ thuật ngữ y khoa kèm mở ngoặc giải thích ngắn gọn bằng tiếng Việt phổ thông. KHÔNG kê đơn hoặc khuyên tự mua thuốc kê đơn.\n"
            "6. Trình bày súc tích (mỗi mục tối đa 3–4 gạch đầu dòng), TUYỆT ĐỐI KHÔNG lặp lại cùng một câu hay cùng một ý."
        )

        # 1. Đưa thông tin Dược thư Quốc gia vào ngữ cảnh (chỉ hiện liều dùng cho thuốc OTC)
        drug_info_blocks = []
        drug_check = query_analysis.get("drug_check", {})
        for d in drug_check.get("mentioned_drugs", [])[:2]:
            is_etc = d["prescription_status"] == "ETC"
            status_lbl = (
                "THUỐC KÊ ĐƠN (Cấm khuyên tự mua, bắt buộc có đơn bác sĩ)"
                if is_etc
                else f"THUỐC KHÔNG KÊ ĐƠN (Phạm vi: {'chỉ dùng ngoài/tại chỗ' if 'EXTERNAL' in d['otc_route_scope'] else 'uống hoặc dùng ngoài'})"
            )
            dose_line = (
                ""
                if is_etc
                else f"\n  Liều dùng chuẩn (Dược thư Quốc gia): {d['sections'].get('lieu_luong_va_cach_dung', '')[:450]}"
            )
            drug_info_blocks.append(
                f"- {d['drug_name_vi']} ({d['international_name_inn']}): {status_lbl}\n"
                f"  Chỉ định: {d['sections']['chi_dinh'][:300]}\n"
                f"  Chống chỉ định: {d['sections']['chong_chi_dinh'][:300]}{dose_line}"
            )
        drug_section = ("\nThông tin Dược thư Quốc gia:\n" + "\n".join(drug_info_blocks) + "\n") if drug_info_blocks else ""

        # 2. Ghép Top Chunks từ Phác đồ Bộ Y tế (giữ ~800 ký tự/chunk để đảm bảo đủ ngữ cảnh & độ chính xác cao)
        chunk_blocks = []
        for idx, ch in enumerate(retrieved_chunks[:3], 1):
            content_trim = ch.get("content", "").strip()[:800]
            doc_name = ch.get("document_title_vi") or ch.get("topic_title") or "Tài liệu Bộ Y tế"
            chunk_blocks.append(
                f"[{idx}] {doc_name} (Trang {ch.get('page_range', '?')}):\n{content_trim}"
            )
        rag_context_str = "\n\n".join(chunk_blocks) if chunk_blocks else "Chưa có trích đoạn trực tiếp."

        triage = query_analysis.get("triage_scenario", {})
        specialties = ", ".join(triage.get("referral_specialties", [])[:2])

        user_prompt = (
            f"Người bệnh hỏi: \"{user_query}\"\n"
            f"{drug_section}\n"
            f"Nguồn tham khảo Bộ Y tế:\n{rag_context_str}\n\n"
            f"Chuyên khoa phù hợp nếu cần đi khám: {specialties}\n\n"
            "Hãy trả lời trực tiếp cho người bệnh theo đúng cấu trúc 3 phần ngắn gọn, rõ ràng (dùng Markdown **in đậm** và gạch đầu dòng `-`):\n"
            "**1. Giải đáp trực tiếp:** (Trả lời thẳng câu hỏi dựa trên nguồn [1], [2], [3], giữ nguyên các con số/điều kiện quan trọng)\n"
            "**2. Việc nên làm & Lưu ý an toàn:** (Hướng dẫn chăm sóc an toàn; nếu có thuốc kê đơn thì nhắc rõ không tự ý mua)\n"
            "**3. Khi nào cần đi khám bác sĩ:** (Nêu các dấu hiệu cảnh báo cần đi khám hoặc gọi 115)"
        )

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
