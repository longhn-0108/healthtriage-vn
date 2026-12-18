import re
from typing import Any, Dict, List, Set


# Trích xuất các con số liều lượng y khoa cụ thể trong văn bản tiếng Việt
_DOSE_EXPR_REGEX = re.compile(
    r"\b(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*"
    r"(mg/kg(?:/ngày|/lần)?|mcg/kg(?:/ngày|/lần)?|mg(?:/ngày|/lần)?|"
    r"g(?:/ngày|/lần)?|gam(?:/ngày|/lần)?|mcg(?:/ngày|/lần)?|ml(?:/ngày|/lần)?|"
    r"viên(?:/ngày|/lần)?|gói(?:/ngày|/lần)?)\b",
    re.I,
)


def _normalize_number_str(num_str: str) -> str:
    """Chuẩn hóa số thực/số nguyên tiếng Việt (vd: '4.000' -> '4000', '0,5' -> '0.5')."""
    s = num_str.strip()
    # Dạng phân cách hàng nghìn tiếng Việt như 4.000 hoặc 1.000
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        s = s.replace(".", "")
    else:
        s = s.replace(",", ".")
    try:
        val = float(s)
        return str(int(val)) if val.is_integer() else f"{val:g}"
    except ValueError:
        return s


def _expand_dose_keys(num_part: str, unit_part: str) -> Set[str]:
    """
    Sinh tập khóa chuẩn hóa cho một giá trị liều (hỗ trợ quy đổi tương đương g <-> mg).
    Ví dụ: '4 g/ngày' <-> {'4 g', '4000 mg'}, '500 mg' <-> {'500 mg', '0.5 g'}.
    """
    unit_base = re.sub(r"/(?:ngày|lần)$", "", unit_part.lower().strip())
    if unit_base == "gam":
        unit_base = "g"

    keys: Set[str] = set()
    parts = re.split(r"\s*[-–]\s*", num_part.strip())
    for p in parts:
        norm = _normalize_number_str(p)
        keys.add(f"{norm} {unit_base}")
        try:
            val = float(norm)
            if unit_base == "g":
                mg_val = val * 1000.0
                mg_str = str(int(mg_val)) if mg_val.is_integer() else f"{mg_val:g}"
                keys.add(f"{mg_str} mg")
            elif unit_base == "mg" and val >= 100.0:
                g_val = val / 1000.0
                g_str = str(int(g_val)) if g_val.is_integer() else f"{g_val:g}"
                keys.add(f"{g_str} g")
        except ValueError:
            pass
    return keys


def _collect_source_dose_keys(
    retrieved_chunks: List[Dict[str, Any]],
    mentioned_drugs: List[Dict[str, Any]],
) -> Set[str]:
    corpus_parts: List[str] = []
    for ch in retrieved_chunks or []:
        corpus_parts.append(str(ch.get("content", "") or ""))
    for d in mentioned_drugs or []:
        secs = d.get("sections", {}) or {}
        for v in secs.values():
            corpus_parts.append(str(v or ""))
        corpus_parts.append(str(d.get("drug_name_vi", "") or ""))
    source_text = "\n".join(corpus_parts)

    keys: Set[str] = set()
    for m in _DOSE_EXPR_REGEX.finditer(source_text):
        keys.update(_expand_dose_keys(m.group(1), m.group(2)))
    return keys


def verify_generated_doses(
    answer_text: str,
    retrieved_chunks: List[Dict[str, Any]],
    mentioned_drugs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Xác minh hậu sinh (Post-Generation Dose Verification) bằng regex:
    Mọi con số liều lượng (mg, g, mcg, ml, mg/kg, viên/ngày...) xuất hiện trong câu trả lời
    của LLM đều phải có mặt (hoặc tương đương đơn vị) trong chunk / chuyên luận đã retrieve.
    """
    if not answer_text:
        return {
            "verified": True,
            "checked_doses": [],
            "unverified_doses": [],
            "warning_note": "",
        }

    source_keys = _collect_source_dose_keys(retrieved_chunks, mentioned_drugs)
    checked: List[str] = []
    unverified: List[str] = []
    seen_unverified: Set[str] = set()

    for m in _DOSE_EXPR_REGEX.finditer(answer_text):
        raw_expr = m.group(0).strip()
        checked.append(raw_expr)
        expr_keys = _expand_dose_keys(m.group(1), m.group(2))
        if not (expr_keys & source_keys):
            low_expr = raw_expr.lower()
            if low_expr not in seen_unverified:
                seen_unverified.add(low_expr)
                unverified.append(raw_expr)

    if unverified:
        dose_list = ", ".join(f"`{u}`" for u in unverified[:5])
        warning_note = (
            "\n\n⚠️ **[Kiểm chứng liều tự động]:** Các con số liều lượng sau chưa được tìm thấy trực tiếp "
            f"trong trích đoạn tài liệu Bộ Y tế / Dược thư đã truy xuất: {dose_list}. "
            "Vui lòng đối chiếu trực tiếp tờ hướng dẫn sử dụng hoặc hỏi bác sĩ/dược sĩ trước khi dùng."
        )
        return {
            "verified": False,
            "checked_doses": checked,
            "unverified_doses": unverified,
            "warning_note": warning_note,
        }

    return {
        "verified": True,
        "checked_doses": checked,
        "unverified_doses": [],
        "warning_note": "",
    }
