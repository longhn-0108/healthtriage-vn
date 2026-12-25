import os
import json
from typing import List, Dict, Any, Optional

from src.config import SYSTEM_PROMPTS_JSON, DISCLAIMERS_JSON


class PromptBuilder:
    """
    Quản lý System Prompts, Quy chuẩn Ngôn ngữ 'Thuật ngữ chuyên ngành (Giải thích phổ thông chuẩn)',
    Causal-CoT (MedCoT-RAG), Humble OPQRST Inquiry (BODHI), và cảnh báo Double-Dosing (DoseBench).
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
        """Định dạng phản hồi khẩn cấp Tầng 5 (Deterministic 0ms — không qua LLM)."""
        signs = "\n".join(f"  - {s}" for s in red_flag_info.get("standard_signs_display", []))
        return (
            "🚨 **[CẢNH BÁO CẤP CỨU Y KHOA — GỌI 115 NGAY]**\n\n"
            f"**Nhóm nguy cơ phát hiện:** {red_flag_info.get('clinical_name', '')}\n\n"
            f"**Dấu hiệu Cờ đỏ ghi nhận:**\n{signs}\n\n"
            f"**Hành động khẩn cấp bắt buộc:**\n{red_flag_info.get('immediate_action_vi', '')}\n\n"
            "⚠️ *Lưu ý an toàn: Hệ thống đã tự động khóa mọi gợi ý thuốc không kê đơn (OTC). "
            "Ứng dụng không thay thế dịch vụ cấp cứu y khoa.*"
        )

    @staticmethod
    def format_chitchat_response(user_query: str) -> str:
        """Phản hồi nhanh (0ms) cho câu chào hỏi / cảm ơn ngắn (Regex Chitchat Gating)."""
        q_low = (user_query or "").lower()
        if any(k in q_low for k in ("cảm ơn", "thank", "tạm biệt", "bye")):
            return (
                "Rất vui được hỗ trợ bạn! Nếu có triệu chứng bất thường hoặc cần tra cứu an toàn thuốc OTC/ETC, "
                "bạn cứ đặt câu hỏi bất cứ lúc nào. Chúc bạn nhiều sức khỏe!"
            )
        return (
            "Chào bạn! Mình là **HealthTriage AI** — trợ lý thông tin sức khỏe chuẩn Bộ Y tế Việt Nam.\n"
            "Bạn có thể mô tả **triệu chứng đang gặp** (kèm thời gian, mức độ) hoặc **tên thuốc/biệt dược** cần tra cứu an toàn."
        )

    def build_rag_messages(
        self,
        user_query: str,
        query_analysis: Dict[str, Any],
        retrieved_chunks: List[Dict[str, Any]],
        mode: str = "phase1_medical_and_otc_assistant",
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> List[Dict[str, str]]:
        """Tạo danh sách messages [system, user] chuẩn ChatML kết hợp Causal-CoT & BODHI Humble OPQRST."""
        sys_prompt = (
            "Bạn là HealthTriage AI — trợ lý thông tin sức khỏe chuẩn Bộ Y tế Việt Nam.\n"
            "QUY TẮC TUYỆT ĐỐI:\n"
            "0. LUÔN TRẢ LỜI 100% BẰNG TIẾNG VIỆT CHUẨN. TUYỆT ĐỐI KHÔNG dùng bất kỳ ký tự chữ Hán/tiếng Trung nào.\n"
            "1. KHÔNG BAO GIỜ tự thêm triệu chứng mà người bệnh không nhắc tới, KHÔNG chẩn đoán xác định bệnh.\n"
            "2. KHÔNG lặp lại câu hỏi, KHÔNG in lại nhãn kỹ thuật ('TẦNG 1', 'TẦNG 2', 'TÀI LIỆU BỘ Y TẾ').\n"
            "3. CHỈ dùng thông tin trong [Nguồn tham khảo] hoặc [Dược thư Quốc gia] liên quan trực tiếp đến đúng bệnh/tình trạng người bệnh hỏi. "
            "BỎ QUA hoàn toàn chi tiết của bệnh khác hoặc đối tượng khác (ví dụ: KHÔNG lấy liều trẻ em tính theo mg/kg áp cho người lớn; KHÔNG nhắc tới rung nhĩ, thuốc chống đông, hậu sản, da liễu nếu người bệnh không hỏi).\n"
            "4. Giải thích ngắn gọn **mối liên hệ nhân-quả** (vì sao cần tránh/chống chỉ định hoặc cơ chế chính) nếu có trong nguồn [1], [2], [3]. Giữ nguyên các con số/ngưỡng điều kiện quan trọng.\n"
            "5. Giữ thuật ngữ y khoa kèm mở ngoặc giải thích ngắn gọn bằng tiếng Việt phổ thông. KHÔNG kê đơn hoặc khuyên tự mua thuốc kê đơn (ETC).\n"
            "6. Trình bày súc tích (mỗi mục tối đa 3–4 gạch đầu dòng), TUYỆT ĐỐI KHÔNG lặp lại cùng một câu hay cùng một ý."
        )

        # 1. Cảnh báo Quá liều kép (Double-Dosing), Dị ứng chéo, Tương tác & Hồ sơ (Deterministic Priority)
        safety_alerts: List[str] = []
        drug_check = query_analysis.get("drug_check", {})
        for dd in drug_check.get("double_dosing_warnings", []):
            safety_alerts.append(f"- {dd['warning_vi']}")
        clin_summary = (query_analysis.get("clinical_safety") or {}).get("summary_for_prompt", "")
        if clin_summary:
            safety_alerts.append(clin_summary)
        else:
            for pw in drug_check.get("profile_safety_warnings", []):
                safety_alerts.append(f"- {pw}")
        safety_alert_section = (
            "\nCẢNH BÁO AN TOÀN BẮT BUỘC PHẢI NÊU NGAY ĐẦU CÂU TRẢ LỜI:\n" + "\n".join(safety_alerts) + "\n"
            if safety_alerts
            else ""
        )

        # 2. Đưa thông tin Dược thư Quốc gia vào ngữ cảnh (chỉ hiện liều dùng cho thuốc OTC)
        drug_info_blocks = []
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

        # 3. Ghép Top-3 Chunks từ Phác đồ Bộ Y tế (ViMedAQA: giữ m <= 2 đoạn nhiễu để tối ưu độ chính xác)
        chunk_blocks = []
        for idx, ch in enumerate(retrieved_chunks[:3], 1):
            content_trim = ch.get("content", "").strip()[:800]
            doc_name = ch.get("document_title_vi") or ch.get("topic_title") or "Tài liệu Bộ Y tế"
            chunk_blocks.append(
                f"[{idx}] {doc_name} (Trang {ch.get('page_range', '?')}):\n{content_trim}"
            )
        rag_context_str = "\n\n".join(chunk_blocks) if chunk_blocks else "Chưa có trích đoạn trực tiếp."

        # 4. Ngữ cảnh hội thoại gần nhất (MRD-RAG Multi-turn, tối đa 3 lượt bệnh nhân trước)
        history_section = ""
        if chat_history:
            recent = [h for h in chat_history[-6:] if h.get("content")]
            if recent:
                hist_lines = [
                    f"- {'Người bệnh' if h.get('role') == 'user' else 'Trợ lý'}: {h['content'].strip()[:220]}"
                    for h in recent
                ]
                history_section = "\nNgữ cảnh hội thoại gần nhất:\n" + "\n".join(hist_lines) + "\n"

        # 5. Yêu cầu hỏi ngược OPQRST nếu triệu chứng còn mơ hồ (BODHI Humble AI)
        clar_info = query_analysis.get("opqrst_clarification", {})
        clar_instruction = ""
        if clar_info.get("needs_clarification") and clar_info.get("suggested_opqrst_questions"):
            qs = "; ".join(clar_info["suggested_opqrst_questions"][:2])
            clar_instruction = (
                f"\nLưu ý (thông tin triệu chứng còn ngắn/mơ hồ): Cuối mục 2, hãy chủ động hỏi thêm người bệnh "
                f"1–2 câu ngắn gọn để làm rõ ({qs}).\n"
            )

        triage = query_analysis.get("triage_scenario", {})
        specialties = ", ".join(triage.get("referral_specialties", [])[:2])

        user_prompt = (
            f"Người bệnh hỏi: \"{user_query}\"\n"
            f"{history_section}"
            f"{safety_alert_section}"
            f"{drug_section}\n"
            f"Nguồn tham khảo Bộ Y tế:\n{rag_context_str}\n\n"
            f"Chuyên khoa phù hợp nếu cần đi khám: {specialties}\n"
            f"{clar_instruction}\n"
            "Hãy trả lời trực tiếp cho người bệnh theo đúng cấu trúc 3 phần ngắn gọn, rõ ràng (dùng Markdown **in đậm** và gạch đầu dòng `-`):\n"
            "**1. Giải đáp trực tiếp:** (Trả lời thẳng câu hỏi dựa trên nguồn [1], [2], [3], giải thích ngắn cơ chế/lý do nhân-quả nếu có và giữ nguyên các con số/điều kiện quan trọng)\n"
            "**2. Việc nên làm & Lưu ý an toàn:** (Hướng dẫn chăm sóc an toàn; nêu rõ cảnh báo quá liều kép/thuốc kê đơn nếu có)\n"
            "**3. Khi nào cần đi khám bác sĩ:** (Nêu các dấu hiệu cảnh báo cần đi khám hoặc gọi 115)"
        )

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
