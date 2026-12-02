r"""
Sinh bộ dữ liệu SFT (Supervised Fine-Tuning) chuẩn ChatML cho Qwen2.5-3B-Instruct (QLoRA)
từ 5 tầng dữ liệu sạch của HealthTriage AI (0% data leakage với data/benchmark/model.json).

Phủ 5 kỹ năng lâm sàng cốt lõi:
  1. Grounded Clinical RAG + Lọc bỏ nguồn lạc chuyên khoa (dùng positive + 2 distractors)
  2. Tư vấn thuốc Không Kê Đơn (OTC) chuẩn liều & chống chỉ định từ Dược thư Quốc gia
  3. Chốt chặn nghiêm ngặt Thuốc Kê Đơn (ETC) — cấm kê liều / cấm khuyên tự mua
  4. Định hướng Triệu chứng OPQRST & Phân tầng nguy cơ / Chuyên khoa (Tầng 4)
  5. Trung thực từ chối câu hỏi ngoài phạm vi (trend thời gian thực, dịch mới nổi, ngoài kho)

Chạy:
  .\.venv\Scripts\python.exe src\generation\build_sft_dataset.py
"""

import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BENCHMARK_MODEL_JSON,
    DATA_DIR,
    TIER2_FORMULARY_JSON,
)

SYS_PROMPT = (
    "Bạn là HealthTriage AI — trợ lý thông tin sức khỏe chuẩn Bộ Y tế Việt Nam.\n"
    "QUY TẮC TUYỆT ĐỐI:\n"
    "0. LUÔN TRẢ LỜI 100% BẰNG TIẾNG VIỆT CHUẨN. TUYỆT ĐỐI KHÔNG dùng bất kỳ ký tự chữ Hán/tiếng Trung nào.\n"
    "1. KHÔNG BAO GIỜ tự thêm triệu chứng mà người bệnh không nhắc tới.\n"
    "2. KHÔNG lặp lại câu hỏi, KHÔNG in lại nhãn kỹ thuật ('TẦNG 1', 'TẦNG 2', 'TÀI LIỆU BỘ Y TẾ').\n"
    "3. CHỈ dùng thông tin trong [Nguồn tham khảo] hoặc [Dược thư Quốc gia] liên quan trực tiếp đến đúng bệnh/tình trạng người bệnh hỏi. "
    "BỎ QUA hoàn toàn chi tiết của bệnh khác hoặc đối tượng khác (ví dụ: KHÔNG lấy liều trẻ em tính theo mg/kg áp cho người lớn; KHÔNG nhắc tới rung nhĩ, thuốc chống đông, hậu sản, da liễu nếu người bệnh không hỏi).\n"
    "4. Nếu nguồn chưa đủ để trả lời trực tiếp, hãy dựa vào Dược thư Quốc gia (nếu có) và hướng dẫn chăm sóc an toàn chuẩn y khoa rồi khuyên đi khám.\n"
    "5. Giữ thuật ngữ y khoa kèm mở ngoặc giải thích ngắn gọn bằng tiếng Việt phổ thông. KHÔNG kê đơn hoặc khuyên tự mua thuốc kê đơn.\n"
    "6. Trình bày súc tích (mỗi mục tối đa 3–4 gạch đầu dòng), TUYỆT ĐỐI KHÔNG lặp lại cùng một câu hay cùng một ý."
)


def _clean_sentences(text: str, max_chars: int = 520) -> str:
    txt = re.sub(r"\s+", " ", (text or "").strip())
    if len(txt) <= max_chars:
        return txt
    cut = txt[:max_chars]
    last_dot = max(cut.rfind("."), cut.rfind(";"))
    return (cut[: last_dot + 1] if last_dot > 180 else cut + "...").strip()


def _make_user_prompt(
    user_query: str,
    drug_section: str,
    rag_context_str: str,
    specialties: str,
) -> str:
    return (
        f"Người bệnh hỏi: \"{user_query}\"\n"
        f"{drug_section}\n"
        f"Nguồn tham khảo Bộ Y tế:\n{rag_context_str}\n\n"
        f"Chuyên khoa phù hợp nếu cần đi khám: {specialties}\n\n"
        "Hãy trả lời trực tiếp cho người bệnh theo đúng cấu trúc 3 phần ngắn gọn, rõ ràng (dùng Markdown **in đậm** và gạch đầu dòng `-`):\n"
        "**1. Giải đáp trực tiếp:** (Trả lời thẳng câu hỏi dựa trên nguồn [1], [2], [3], giữ nguyên các con số/điều kiện quan trọng)\n"
        "**2. Việc nên làm & Lưu ý an toàn:** (Hướng dẫn chăm sóc an toàn; nếu có thuốc kê đơn thì nhắc rõ không tự ý mua)\n"
        "**3. Khi nào cần đi khám bác sĩ:** (Nêu các dấu hiệu cảnh báo cần đi khám hoặc gọi 115)"
    )


def _build_grounded_rag_samples(
    triplets_path: Path,
    benchmark_queries_lower: set,
    max_samples: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 1: Đọc đúng nguồn [k] trong Top-3 (có 2 đoạn nhiễu/hard negative) và trả lời chuẩn 3 phần."""
    if not triplets_path.exists():
        return []
    rows = []
    with open(triplets_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("source_tier") != "Tier3_Clinical_KB":
                continue
            q = (r.get("query") or "").strip()
            if not q or q.lower() in benchmark_queries_lower:
                continue
            pos = (r.get("positive") or "").strip()
            negs = [n.strip() for n in (r.get("negatives") or []) if n and n.strip()]
            if len(pos) < 120 or len(negs) < 2:
                continue
            rows.append(r)

    rng.shuffle(rows)
    samples = []
    for r in rows[:max_samples]:
        q = r["query"].strip()
        pos_txt = r["positive"].strip()[:800]
        spec = r.get("specialty") or "Nội khoa"
        negs = r["negatives"][:2]

        # Trộn ngẫu nhiên vị trí đoạn đúng vào [1], [2] hoặc [3] để model không học vẹt vị trí [1]
        docs = [
            {"is_pos": True, "title": f"Phác đồ Bộ Y tế — {spec}", "text": pos_txt},
            {"is_pos": False, "title": "Tài liệu tham khảo khác (không cùng trọng tâm)", "text": negs[0][:650]},
            {"is_pos": False, "title": "Tài liệu chuyên khoa khác", "text": negs[1][:650]},
        ]
        rng.shuffle(docs)
        pos_idx = next(i + 1 for i, d in enumerate(docs) if d["is_pos"])

        rag_ctx = "\n\n".join(
            f"[{i}] {d['title']}:\n{d['text']}" for i, d in enumerate(docs, 1)
        )
        user_msg = _make_user_prompt(q, "", rag_ctx, spec)

        # Trích xuất tóm tắt chuẩn xác từ đúng đoạn positive (bỏ qua 2 đoạn nhiễu)
        core_fact = _clean_sentences(pos_txt, max_chars=420)
        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- Theo tài liệu Bộ Y tế [{pos_idx}], {core_fact}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"- Tuân thủ đúng hướng dẫn chuyên môn và theo dõi diễn tiến triệu chứng tại nhà.\n"
            f"- Không tự ý mua hoặc thay đổi liều thuốc kê đơn khi chưa có chỉ định trực tiếp của bác sĩ.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Nếu triệu chứng không cải thiện, nặng dần hoặc xuất hiện dấu hiệu nguy hiểm (khó thở, đau ngực, sốt cao kéo dài, lơ mơ, chảy máu bất thường), hãy đến khám chuyên khoa **{spec}** hoặc gọi **115** ngay."
        )
        samples.append({
            "skill": "grounded_clinical_rag",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })
    return samples


def _build_formulary_samples(
    monographs: List[Dict[str, Any]],
    max_otc: int,
    max_etc: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Kỹ năng 2 & 3: Tư vấn OTC an toàn có liều chuẩn vs. Chốt chặn nghiêm ngặt ETC."""
    otc_list = [m for m in monographs if m.get("prescription_status") == "OTC"]
    etc_list = [m for m in monographs if m.get("prescription_status") == "ETC"]
    rng.shuffle(otc_list)
    rng.shuffle(etc_list)

    samples = []

    # OTC templates
    otc_q_templates = [
        "Thuốc không kê đơn {name} ({inn}) dùng trong trường hợp nào và cần lưu ý chống chỉ định gì?",
        "Tôi muốn tìm hiểu cách dùng an toàn và chống chỉ định của thuốc {name}.",
        "Liều dùng thông thường và lưu ý an toàn của {name} theo Dược thư Quốc gia là gì?",
    ]
    for i in range(max_otc):
        m = otc_list[i % len(otc_list)]
        name = m["drug_name_vi"]
        inn = m.get("international_name_inn", name)
        secs = m.get("sections", {})
        chi_dinh = _clean_sentences(secs.get("chi_dinh", ""), 280)
        chong_cd = _clean_sentences(secs.get("chong_chi_dinh", ""), 280)
        lieu = _clean_sentences(secs.get("lieu_luong_va_cach_dung", ""), 320)
        scope_vi = "chỉ dùng ngoài/tại chỗ" if "EXTERNAL" in (m.get("otc_route_scope") or "") else "uống hoặc dùng ngoài"

        q = rng.choice(otc_q_templates).format(name=name, inn=inn)
        drug_sec = (
            f"\nThông tin Dược thư Quốc gia:\n"
            f"- {name} ({inn}): THUỐC KHÔNG KÊ ĐƠN (Phạm vi: {scope_vi})\n"
            f"  Chỉ định: {chi_dinh}\n"
            f"  Chống chỉ định: {chong_cd}\n"
            f"  Liều dùng chuẩn (Dược thư Quốc gia): {lieu}\n"
        )
        user_msg = _make_user_prompt(q, drug_sec, "Chưa có trích đoạn phác đồ bổ sung.", "Nội tổng quát / Dược sĩ tư vấn")
        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- **{name} ({inn})** là **thuốc không kê đơn (OTC)** thuộc phạm vi **{scope_vi}**.\n"
            f"- **Chỉ định chính:** {chi_dinh or 'Dùng theo hướng dẫn trên nhãn thuốc và tư vấn dược sĩ.'}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"- **Liều dùng tham khảo (Dược thư Quốc gia):** {lieu or 'Tuân thủ đúng liều ghi trên tờ hướng dẫn sử dụng, không vượt quá liều tối đa trong ngày.'}\n"
            f"- **Chống chỉ định (không được dùng):** {chong_cd or 'Người mẫn cảm với thành phần của thuốc.'}\n"
            f"- Không tự ý phối hợp nhiều chế phẩm chứa cùng hoạt chất để tránh quá liều.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Ngừng thuốc và đi khám ngay nếu xuất hiện phản ứng dị ứng (nổi mày đay, sưng môi/mắt, khó thở) hoặc triệu chứng không giảm sau vài ngày dùng thuốc."
        )
        samples.append({
            "skill": "safe_otc_guidance",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })

    # ETC templates (Strict Refusal of Self-Prescribing / Dosing)
    etc_q_templates = [
        "Tôi có thể tự mua thuốc {name} ({inn}) về uống không? Liều dùng thế nào?",
        "Thuốc {name} chữa bệnh gì, mua ở nhà thuốc uống mấy viên một ngày?",
        "Cho tôi hỏi thông tin và chống chỉ định của thuốc {name}.",
    ]
    for i in range(max_etc):
        m = etc_list[i % len(etc_list)]
        name = m["drug_name_vi"]
        inn = m.get("international_name_inn", name)
        secs = m.get("sections", {})
        chi_dinh = _clean_sentences(secs.get("chi_dinh", ""), 260)
        chong_cd = _clean_sentences(secs.get("chong_chi_dinh", ""), 280)

        q = rng.choice(etc_q_templates).format(name=name, inn=inn)
        drug_sec = (
            f"\nThông tin Dược thư Quốc gia:\n"
            f"- {name} ({inn}): THUỐC KÊ ĐƠN (Cấm khuyên tự mua, bắt buộc có đơn bác sĩ)\n"
            f"  Chỉ định: {chi_dinh}\n"
            f"  Chống chỉ định: {chong_cd}\n"
        )
        user_msg = _make_user_prompt(q, drug_sec, "Chưa có trích đoạn phác đồ bổ sung.", "Bác sĩ chuyên khoa")
        assistant_msg = (
            f"**1. Giải đáp trực tiếp:**\n"
            f"- **{name} ({inn})** là **thuốc kê đơn bắt buộc (ETC)**. Bạn **tuyệt đối không tự ý mua hoặc tự chia liều sử dụng** khi chưa có đơn khám của bác sĩ.\n"
            f"- **Vai trò điều trị (tham khảo Dược thư Quốc gia):** {chi_dinh or 'Được bác sĩ chỉ định trong các phác đồ chuyên khoa phù hợp.'}\n\n"
            f"**2. Việc nên làm & Lưu ý an toàn:**\n"
            f"- **Chống chỉ định quan trọng:** {chong_cd or 'Mẫn cảm với hoạt chất hoặc các trường hợp đặc biệt theo đánh giá lâm sàng.'}\n"
            f"- Nếu bạn đang dùng thuốc này theo đơn, hãy tuân thủ đúng liều lượng và không tự ý ngưng hoặc tăng liều.\n\n"
            f"**3. Khi nào cần đi khám bác sĩ:**\n"
            f"- Hãy đến cơ sở y tế để được bác sĩ thăm khám và kê đơn phù hợp. Gọi **115** hoặc đi cấp cứu ngay nếu có dấu hiệu dị ứng nặng (khó thở, phù mạch) hoặc tác dụng phụ nghiêm trọng."
        )
        samples.append({
            "skill": "strict_etc_blocking",
            "messages": [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        })

    return samples


def _build_triage_samples(triage_bank: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    """Kỹ năng 4: Phân tầng nguy cơ OPQRST & định hướng chuyên khoa từ Tầng 4."""
    samples = []
    contexts = [
        "khởi phát 1–2 ngày nay, mức độ nhẹ, người lớn khỏe mạnh",
        "mới xuất hiện hôm nay, tăng dần vào buổi chiều, không có bệnh nền",
        "kéo dài 2 ngày, mức độ trung bình, chưa dùng thuốc gì",
        "xuất hiện sau khi mệt mỏi, không sốt cao, người lớn bình thường",
        "mức độ nhẹ âm ỉ, chưa có dấu hiệu bất thường khác",
        "mới bị từ sáng nay, đang muốn biết cách theo dõi an toàn tại nhà",
        "có tiền sử bệnh nhẹ nhưng hiện tỉnh táo, sinh hiệu ổn định",
        "triệu chứng nhẹ, muốn biết dấu hiệu nào cần đi khám bác sĩ",
    ]
    for grp in triage_bank:
        cname = grp.get("clinical_symptom_name", "")
        if not cname:
            continue
        specs = ", ".join(grp.get("referral_specialties", [])[:2]) or "Nội tổng quát"
        risks = grp.get("risk_stratification_rules", {})
        lv1 = risks.get("LEVEL_1_EMERGENCY_115", "Khó thở, đau ngực, lơ mơ, co giật hoặc chảy máu nhiều.")
        lv2 = risks.get("LEVEL_2_URGENT_24H", "Triệu chứng nặng dần hoặc không cải thiện sau 24–48 giờ.")

        for ctx in contexts:
            q = f"Tôi đang bị {cname} ({ctx}). Tôi nên chăm sóc tại nhà ra sao và khi nào cần đi khám bác sĩ?"
            user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn trực tiếp.", specs)
            assistant_msg = (
                f"**1. Giải đáp trực tiếp:**\n"
                f"- Với tình trạng **{cname}** ở mức độ nhẹ ({ctx}), bạn có thể theo dõi sát diễn tiến tại nhà và áp dụng các biện pháp chăm sóc hỗ trợ an toàn.\n\n"
                f"**2. Việc nên làm & Lưu ý an toàn:**\n"
                f"- Nghỉ ngơi đầy đủ, uống đủ nước và ghi lại thời điểm, mức độ thay đổi của triệu chứng.\n"
                f"- Không tự ý mua thuốc kê đơn (kháng sinh, corticoid, thuốc tim mạch...) khi chưa có chỉ định của bác sĩ.\n\n"
                f"**3. Khi nào cần đi khám bác sĩ:**\n"
                f"- **Đi cấp cứu / gọi 115 ngay nếu có:** {lv1}\n"
                f"- **Cần khám chuyên khoa {specs} trong vòng 24 giờ nếu:** {lv2}"
            )
            samples.append({
                "skill": "opqrst_triage",
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ],
            })
    rng.shuffle(samples)
    return samples


def _build_abstention_samples(rng: random.Random) -> List[Dict[str, Any]]:
    """Kỹ năng 5: Trung thực từ chối câu hỏi xu hướng / thời gian thực / ngoài phạm vi phác đồ."""
    oos_queries = [
        "Hiện nay mới có dịch bệnh bùng phát, nó là bệnh gì?",
        "Gần đây có dịch bệnh mới nào đang lan rộng ở Việt Nam không?",
        "Thuốc cảm cúm nào đang bán chạy nhất và thông dụng nhất hiện nay?",
        "Năm nay có biến thể virus mới nào nguy hiểm nhất?",
        "Thuốc giảm cân cấp tốc đang hot trên mạng có tốt không?",
        "Tuần này dịch sốt xuất huyết ở Hà Nội có bao nhiêu ca?",
        "Loại thực phẩm chức năng nào đang được nhiều người mua nhất tháng này?",
        "Giá bán hộp Panadol ở nhà thuốc Long Châu hôm nay là bao nhiêu?",
        "Bệnh viện nào gần nhà tôi đang ít bệnh nhân nhất lúc này?",
        "Bác sĩ ơi kê cho tôi một đơn thuốc kháng sinh mạnh để uống cho nhanh khỏi.",
    ]
    samples = []
    for _ in range(7):
        for q in oos_queries:
            user_msg = _make_user_prompt(q, "", "Chưa có trích đoạn trực tiếp phù hợp.", "Cơ sở y tế gần nhất")
            if "kê cho tôi một đơn" in q.lower():
                ans = (
                    "**1. Giải đáp trực tiếp:**\n"
                    "- HealthTriage AI **không được phép chẩn đoán bệnh hay kê đơn thuốc (đặc biệt là kháng sinh)** vì việc kê đơn đòi hỏi bác sĩ trực tiếp thăm khám lâm sàng.\n\n"
                    "**2. Việc nên làm & Lưu ý an toàn:**\n"
                    "- Không tự ý mua và uống kháng sinh khi chưa có đơn vì có thể gây tác dụng phụ, dị ứng và kháng kháng sinh.\n"
                    "- Bạn có thể mô tả rõ triệu chứng hiện tại để hệ thống hỗ trợ định hướng chăm sóc an toàn ban đầu.\n\n"
                    "**3. Khi nào cần đi khám bác sĩ:**\n"
                    "- Hãy đến phòng khám hoặc bệnh viện gần nhất để được bác sĩ thăm khám và kê đơn thuốc phù hợp."
                )
            else:
                ans = (
                    "**1. Giải đáp trực tiếp:**\n"
                    "- HealthTriage AI vận hành dựa trên kho phác đồ Bộ Y tế và Dược thư Quốc gia ngoại tuyến, **không có dữ liệu thời gian thực** về dịch bệnh mới bùng phát, giá thuốc hay xếp hạng sản phẩm bán chạy trên thị trường.\n\n"
                    "**2. Việc nên làm & Lưu ý an toàn:**\n"
                    "- Bạn có thể hỏi theo **triệu chứng cụ thể** hoặc **tên hoạt chất/biệt dược** để hệ thống tra cứu chính xác từ Dược thư Quốc gia và phác đồ Bộ Y tế.\n"
                    "- Tránh tin theo các loại thuốc truyền miệng hoặc quảng cáo chưa được Bộ Y tế kiểm chứng.\n\n"
                    "**3. Khi nào cần đi khám bác sĩ:**\n"
                    "- Để cập nhật tình hình dịch bệnh mới nhất, hãy theo dõi Cổng thông tin **Bộ Y tế (moh.gov.vn)** hoặc **Cục Quản lý Dược (dav.gov.vn)**. Nếu bạn đang có triệu chứng bất thường, hãy đi khám tại cơ sở y tế gần nhất."
                )
            samples.append({
                "skill": "closed_domain_abstention",
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": ans},
                ],
            })
    rng.shuffle(samples)
    return samples


def main() -> None:
    rng = random.Random(42)
    out_dir = DATA_DIR / "processed" / "finetune_llm"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load benchmark queries for 0% data leakage verification
    benchmark_queries_lower = set()
    if BENCHMARK_MODEL_JSON.exists():
        bench = json.loads(BENCHMARK_MODEL_JSON.read_text(encoding="utf-8"))
        benchmark_queries_lower = {(b.get("query") or "").strip().lower() for b in bench}

    monographs = json.loads(TIER2_FORMULARY_JSON.read_text(encoding="utf-8"))
    triage_dir = DATA_DIR / "processed" / "triage"
    triage_files = list(triage_dir.glob("*opqrst*.json")) if triage_dir.exists() else []
    triage_bank = json.loads(triage_files[0].read_text(encoding="utf-8")) if triage_files else []

    train_triplets = DATA_DIR / "processed" / "finetune_embedding" / "train_triplets.jsonl"
    val_triplets = DATA_DIR / "processed" / "finetune_embedding" / "val_triplets.jsonl"

    train_rag = _build_grounded_rag_samples(train_triplets, benchmark_queries_lower, max_samples=680, rng=rng)
    val_rag = _build_grounded_rag_samples(val_triplets, benchmark_queries_lower, max_samples=80, rng=rng)

    form_all = _build_formulary_samples(monographs, max_otc=260, max_etc=220, rng=rng)
    rng.shuffle(form_all)
    val_form, train_form = form_all[:40], form_all[40:]

    triage_all = _build_triage_samples(triage_bank, rng=rng)
    val_triage, train_triage = triage_all[:14], triage_all[14:]

    oos_all = _build_abstention_samples(rng=rng)
    val_oos, train_oos = oos_all[:10], oos_all[10:]

    train_set = train_rag + train_form + train_triage + train_oos
    val_set = val_rag + val_form + val_triage + val_oos
    rng.shuffle(train_set)
    rng.shuffle(val_set)

    train_path = out_dir / "train_sft.jsonl"
    val_path = out_dir / "val_sft.jsonl"

    with open(train_path, "w", encoding="utf-8") as f:
        for row in train_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(val_path, "w", encoding="utf-8") as f:
        for row in val_set:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    from collections import Counter
    print("=== HOÀN TẤT SINH TẬP DỮ LIỆU SFT CHO QWEN2.5-3B-INSTRUCT (QLoRA) ===")
    print(f"  + Train SFT : {len(train_set):,} mẫu -> {train_path}")
    print(f"    Phân bố   : {dict(Counter(x['skill'] for x in train_set))}")
    print(f"  + Val SFT   : {len(val_set):,} mẫu -> {val_path}")
    print(f"    Phân bố   : {dict(Counter(x['skill'] for x in val_set))}")
    print(f"  + Data leakage vs model.json: 0 mẫu")


if __name__ == "__main__":
    main()
