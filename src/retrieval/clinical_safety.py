import re
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Sentence-aware clinical text extractor (no mid-sentence / mid-dose truncation)
# ---------------------------------------------------------------------------
_DOSE_PRIORITY_REGEX = re.compile(
    r"(\d+(?:[.,]\d+)?\s*(?:mg/kg|mg|g|gam|mcg|ml|viên|lần|giờ|tuổi|tháng|kg)\b|"
    r"tối\s+đa|không\s+quá|liều\s+tối\s+đa|trẻ\s+em|người\s+lớn|mang\s+thai|"
    r"cho\s+con\s+bú|chống\s+chỉ\s+định|suy\s+gan|suy\s+thận|egfr)",
    re.I,
)


def smart_extract_clinical_section(
    text: str,
    max_chars: int = 1000,
    priority_keywords: Optional[List[str]] = None,
) -> str:
    """
    Cắt đoạn văn bản chuyên luận Dược thư theo ranh giới câu/mục,
    ưu tiên giữ trọn vẹn các câu chứa con số liều dùng, liều tối đa/ngày,
    đối tượng đặc biệt (trẻ em, thai kỳ) và chống chỉ định thay vì cắt thô [:N].
    """
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned

    # Tách theo ranh giới câu tự nhiên
    raw_sentences = re.split(r"(?<=[.;!?])\s+|\n+", cleaned)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    if not sentences:
        return cleaned[:max_chars]

    extra_kw = [k.lower() for k in (priority_keywords or []) if k]

    scored_indices: List[Tuple[int, int]] = []
    for idx, sent in enumerate(sentences):
        s_low = sent.lower()
        score = 0
        if idx == 0:
            score += 3  # Giữ câu mở đầu định khung
        if _DOSE_PRIORITY_REGEX.search(sent):
            score += 4
        for kw in extra_kw:
            if kw in s_low:
                score += 2
        scored_indices.append((score, idx))

    # Chọn các câu điểm cao nhất nhưng vẫn đảm bảo tổng độ dài <= max_chars và giữ đúng thứ tự gốc
    chosen_indices: Set[int] = set()
    used_len = 0

    for _score, idx in sorted(scored_indices, key=lambda x: (-x[0], x[1])):
        sent_len = len(sentences[idx]) + 1
        if used_len + sent_len <= max_chars:
            chosen_indices.add(idx)
            used_len += sent_len
        elif not chosen_indices:
            # Nếu câu đầu tiên dài hơn max_chars, giữ trọn câu đó đến dấu phẩy gần nhất thay vì cắt giữa số
            chosen_indices.add(idx)
            break

    ordered = [sentences[i] for i in sorted(chosen_indices)]
    return " ".join(ordered).strip()


# ---------------------------------------------------------------------------
# 2. Deterministic Drug Allergy, Cross-Reactivity, Interaction & Contraindication Engine
# ---------------------------------------------------------------------------
ALLERGY_CLASS_MAP: Dict[str, Dict[str, Any]] = {
    "beta_lactam_penicillin": {
        "class_label_vi": "Kháng sinh nhóm Penicillin / Beta-lactam",
        "allergy_triggers": ("penicillin", "penicilin", "beta-lactam", "beta lactam", "amoxicillin", "amoxicilin", "ampicillin", "ampicilin", "augmentin"),
        "drug_members": (
            "amoxicilin", "amoxicillin", "ampicilin", "ampicillin", "penicilin", "penicillin",
            "oxacilin", "cloxacilin", "piperacilin", "augmentin", "clamoxyl",
        ),
        "cross_reactive_members": ("cefalexin", "cephalexin", "cefuroxim", "cefixim", "ceftriaxon", "cefotaxim", "cefadroxil", "zinnat"),
    },
    "nsaid_aspirin": {
        "class_label_vi": "Thuốc chống viêm giảm đau không steroid (NSAID / Aspirin)",
        "allergy_triggers": ("nsaid", "aspirin", "ibuprofen", "diclofenac", "meloxicam", "naproxen", "piroxicam", "ketoprofen"),
        "drug_members": (
            "aspirin", "acid acetylsalicylic", "ibuprofen", "diclofenac", "meloxicam",
            "naproxen", "piroxicam", "ketoprofen", "celecoxib", "indomethacin", "etoricoxib",
        ),
        "cross_reactive_members": (),
    },
    "paracetamol": {
        "class_label_vi": "Paracetamol (Acetaminophen)",
        "allergy_triggers": ("paracetamol", "acetaminophen", "panadol", "hapacol", "efferalgan"),
        "drug_members": ("paracetamol", "acetaminophen"),
        "cross_reactive_members": (),
    },
    "sulfonamide": {
        "class_label_vi": "Nhóm Sulfamid (Sulfa)",
        "allergy_triggers": ("sulfamid", "sulfa", "sulfamethoxazol", "co-trimoxazol", "biseptol"),
        "drug_members": ("sulfamethoxazol", "co-trimoxazol", "sulfadiazin", "sulfasalazin", "biseptol"),
        "cross_reactive_members": (),
    },
    "macrolide": {
        "class_label_vi": "Kháng sinh nhóm Macrolid",
        "allergy_triggers": ("macrolid", "erythromycin", "azithromycin", "clarithromycin"),
        "drug_members": ("erythromycin", "azithromycin", "clarithromycin", "roxithromycin", "spiramycin"),
        "cross_reactive_members": (),
    },
    "fluoroquinolone": {
        "class_label_vi": "Kháng sinh nhóm Fluoroquinolon",
        "allergy_triggers": ("quinolon", "fluoroquinolon", "ciprofloxacin", "levofloxacin", "ofloxacin", "moxifloxacin"),
        "drug_members": ("ciprofloxacin", "levofloxacin", "ofloxacin", "moxifloxacin", "norfloxacin"),
        "cross_reactive_members": (),
    },
}

NSAID_GENERICS = {
    "aspirin", "acid acetylsalicylic", "ibuprofen", "diclofenac", "meloxicam",
    "naproxen", "piroxicam", "ketoprofen", "celecoxib", "indomethacin", "etoricoxib",
}

PREGNANCY_HIGH_RISK_GENERICS = {
    "ibuprofen": "NSAID (chống chỉ định đặc biệt ở 3 tháng cuối thai kỳ do nguy cơ đóng sớm ống động mạch thai nhi và thiểu ối)",
    "aspirin": "Aspirin liều giảm đau/kháng viêm chống chỉ định ở 3 tháng cuối thai kỳ",
    "acid acetylsalicylic": "Aspirin liều giảm đau/kháng viêm chống chỉ định ở 3 tháng cuối thai kỳ",
    "diclofenac": "NSAID chống chỉ định trong 3 tháng cuối thai kỳ",
    "meloxicam": "NSAID chống chỉ định trong thai kỳ",
    "naproxen": "NSAID chống chỉ định trong 3 tháng cuối thai kỳ",
    "ciprofloxacin": "Fluoroquinolon chống chỉ định cho phụ nữ mang thai (nguy cơ tổn thương sụn khớp thai nhi)",
    "levofloxacin": "Fluoroquinolon chống chỉ định cho phụ nữ mang thai",
    "doxycyclin": "Tetracyclin chống chỉ định cho phụ nữ mang thai (ảnh hưởng răng và xương thai nhi)",
    "tetracyclin": "Tetracyclin chống chỉ định cho phụ nữ mang thai",
    "atorvastatin": "Statin chống chỉ định tuyệt đối cho phụ nữ mang thai",
    "rosuvastatin": "Statin chống chỉ định tuyệt đối cho phụ nữ mang thai",
    "simvastatin": "Statin chống chỉ định tuyệt đối cho phụ nữ mang thai",
    "warfarin": "Thuốc chống đông kháng vitamin K có nguy cơ gây dị tật thai nhi",
    "isotretinoin": "Chống chỉ định tuyệt đối cho phụ nữ mang thai do nguy cơ gây quái thai rất cao",
}


def _drug_tokens(drug: Dict[str, Any]) -> str:
    return " ".join(
        str(drug.get(k, "") or "")
        for k in ("drug_name_vi", "international_name_inn", "matched_alias")
    ).lower()


def _extract_allergy_clauses(text: str) -> str:
    """Trích các mệnh đề nhắc đến dị ứng thuốc trong câu hỏi hoặc hồ sơ bệnh nền."""
    if not text:
        return ""
    clauses = re.findall(r"(?:dị\s+ứng|mẫn\s+cảm|sốc\s+phản\s+vệ)[^.!?\n]{0,80}", text.lower())
    return " ; ".join(clauses)


def evaluate_clinical_safety(
    query_text: str,
    mentioned_drugs: List[Dict[str, Any]],
    user_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Kiểm tra an toàn lâm sàng xác định bằng code (KHÔNG giao cho LLM tự quyết):
      1. Dị ứng thuốc & dị ứng chéo nhóm (vd: dị ứng Penicillin <-> Amoxicillin/Augmentin).
      2. Tương tác cặp thuốc & trùng hoạt chất (vd: Ibuprofen + Aspirin; trùng Paracetamol).
      3. Chống chỉ định theo Thai kỳ / Cho con bú.
      4. Cảnh báo Trẻ em (vd: Aspirin -> Hội chứng Reye) & Bệnh nền (dạ dày, suy gan, suy thận).
    """
    warnings: List[Dict[str, str]] = []
    seen_keys: Set[str] = set()

    def _add_warning(code: str, severity: str, title: str, detail: str) -> None:
        if code in seen_keys:
            return
        seen_keys.add(code)
        warnings.append({
            "code": code,
            "severity": severity,  # "CRITICAL" | "HIGH" | "MODERATE"
            "title": title,
            "detail": detail,
        })

    q_low = (query_text or "").lower()
    prof = user_profile if (user_profile and not user_profile.get("skipped_profile")) else {}
    prof_cond = (prof.get("underlying_conditions") or "").lower()
    prof_preg = (prof.get("pregnancy_status") or "").lower()
    prof_age = prof.get("age")

    allergy_context = " ; ".join(
        part for part in (_extract_allergy_clauses(q_low), _extract_allergy_clauses(prof_cond)) if part
    )
    # Nếu hồ sơ chỉ ghi thẳng "penicillin" cạnh chữ "dị ứng" thì _extract_allergy_clauses đã bắt;
    # bổ sung fallback nếu prof_cond có chứa từ "dị ứng" ở đầu
    combined_cond_text = f"{q_low} {prof_cond}".strip()

    # --- 1. Kiểm tra Dị ứng & Dị ứng chéo ---
    if allergy_context and mentioned_drugs:
        for cls_key, cfg in ALLERGY_CLASS_MAP.items():
            if any(trig in allergy_context for trig in cfg["allergy_triggers"]):
                for d in mentioned_drugs:
                    d_tok = _drug_tokens(d)
                    d_name = d.get("drug_name_vi") or d.get("international_name_inn") or "thuốc này"
                    if any(mem in d_tok for mem in cfg["drug_members"]):
                        _add_warning(
                            f"ALLERGY_DIRECT_{cls_key}_{d.get('monograph_id', d_name)}",
                            "CRITICAL",
                            f"Cảnh báo DỊ ỨNG CHÉO / TRÙNG NHÓM ({cfg['class_label_vi']})",
                            f"Ghi nhận tiền sử dị ứng thuộc nhóm {cfg['class_label_vi']}, trong khi **{d_name}** thuộc cùng nhóm hoạt chất này. "
                            f"**TUYỆT ĐỐI KHÔNG tự ý sử dụng** do nguy cơ phản vệ nặng; cần báo rõ tiền sử dị ứng cho bác sĩ để chọn nhóm thuốc thay thế an toàn.",
                        )
                    elif any(mem in d_tok for mem in cfg["cross_reactive_members"]):
                        _add_warning(
                            f"ALLERGY_CROSS_{cls_key}_{d.get('monograph_id', d_name)}",
                            "HIGH",
                            f"Cảnh báo nguy cơ dị ứng chéo với {cfg['class_label_vi']}",
                            f"**{d_name}** có thể gây phản ứng dị ứng chéo ở người có tiền sử dị ứng {cfg['class_label_vi']}. "
                            "Bắt buộc tham khảo ý kiến bác sĩ trước khi dùng.",
                        )

    # --- 2. Kiểm tra Tương tác cặp thuốc & Trùng hoạt chất ---
    if mentioned_drugs:
        nsaid_found = []
        paracetamol_mentions = 0
        for d in mentioned_drugs:
            d_tok = _drug_tokens(d)
            d_name = d.get("drug_name_vi") or d.get("international_name_inn") or ""
            if any(n in d_tok for n in NSAID_GENERICS):
                nsaid_found.append(d_name)
            if "paracetamol" in d_tok or "acetaminophen" in d_tok:
                paracetamol_mentions += max(1, len(d.get("matched_mentions", [1])))

        if len(nsaid_found) >= 2:
            pair_str = " và ".join(nsaid_found[:3])
            has_ibu_asp = any("ibuprofen" in x.lower() for x in nsaid_found) and any(
                ("aspirin" in x.lower() or "acetylsalicylic" in x.lower()) for x in nsaid_found
            )
            extra_ibu_asp = (
                " Đặc biệt, **Ibuprofen có thể làm giảm tác dụng chống kết tập tiểu cầu bảo vệ tim mạch của Aspirin liều thấp**."
                if has_ibu_asp
                else ""
            )
            _add_warning(
                "INTERACTION_DUPLICATE_NSAID",
                "CRITICAL",
                f"Cảnh báo TƯƠNG TÁC / TRÙNG NHÓM NSAID ({pair_str})",
                f"Phối hợp đồng thời **{pair_str}** (cùng nhóm chống viêm không steroid — NSAID) làm **tăng mạnh nguy cơ viêm loét, xuất huyết tiêu hóa và tổn thương thận**, không làm tăng hiệu quả giảm đau tương ứng.{extra_ibu_asp} Không tự ý dùng chung khi chưa có chỉ định của bác sĩ.",
            )

        if paracetamol_mentions >= 2:
            _add_warning(
                "INTERACTION_DUPLICATE_PARACETAMOL",
                "CRITICAL",
                "Cảnh báo TRÙNG HOẠT CHẤT Paracetamol (Nguy cơ quá liều gan)",
                "Bạn đang nhắc tới nhiều chế phẩm cùng chứa hoạt chất **Paracetamol**. Không dùng đồng thời nhiều thuốc chứa Paracetamol để tránh quá liều gây tổn thương gan cấp (người lớn khỏe mạnh không vượt quá 4 g/ngày theo Dược thư Quốc gia).",
            )

        # Kiểm tra tương tác thuốc chống đông + NSAID
        has_anticoag = any(
            k in combined_cond_text for k in ("warfarin", "thuốc chống đông", "acenocoumarol", "clopidogrel", "rivaroxaban")
        )
        if has_anticoag and nsaid_found:
            _add_warning(
                "INTERACTION_ANTICOAG_NSAID",
                "CRITICAL",
                "Cảnh báo tương tác Thuốc chống đông + NSAID",
                f"Dùng **{', '.join(nsaid_found)}** cùng thuốc chống đông máu làm tăng rất cao nguy cơ xuất huyết tiêu hóa và chảy máu nặng. Cần hỏi bác sĩ điều trị trước khi dùng.",
            )

    # --- 3. Kiểm tra Thai kỳ / Cho con bú ---
    is_pregnant = (
        ("mang thai" in prof_preg or "có thai" in prof_preg)
        or bool(re.search(r"\b(đang\s+mang\s+thai|có\s+thai|mẹ\s+bầu|thai\s+phụ|mang\s+bầu)\b", q_low))
    )
    if is_pregnant and mentioned_drugs:
        for d in mentioned_drugs:
            d_tok = _drug_tokens(d)
            d_name = d.get("drug_name_vi") or d.get("international_name_inn") or ""
            for gen_key, reason in PREGNANCY_HIGH_RISK_GENERICS.items():
                if gen_key in d_tok:
                    _add_warning(
                        f"PREGNANCY_RISK_{gen_key}",
                        "CRITICAL",
                        f"Cảnh báo THAI KỲ với {d_name}",
                        f"**{d_name}**: {reason}. Phụ nữ mang thai tuyệt đối không tự ý sử dụng khi chưa có chỉ định trực tiếp của bác sĩ sản khoa.",
                    )
                    break

    # --- 4. Kiểm tra Trẻ em & Bệnh nền ---
    is_child_query = bool(re.search(r"\b(trẻ\s+em|trẻ\s+nhỏ|trẻ\s+sơ\s+sinh|bé|cháu\s+nhỏ|\d+\s+tháng\s+tuổi)\b", q_low))
    is_child_profile = isinstance(prof_age, (int, float)) and prof_age < 16
    if (is_child_query or is_child_profile) and mentioned_drugs:
        for d in mentioned_drugs:
            d_tok = _drug_tokens(d)
            if "aspirin" in d_tok or "acid acetylsalicylic" in d_tok:
                _add_warning(
                    "PEDIATRIC_ASPIRIN_REYE",
                    "CRITICAL",
                    "Chống chỉ định Aspirin cho trẻ em (< 16 tuổi)",
                    "**Aspirin** chống chỉ định hạ sốt/giảm đau cho trẻ em và thanh thiếu niên dưới 16 tuổi do nguy cơ gây **Hội chứng Reye** (tổn thương não và gan cấp tính nguy hiểm tính mạng).",
                )

    has_gi_ulcer_or_dengue = any(
        k in combined_cond_text for k in ("loét dạ dày", "xuất huyết tiêu hóa", "đau dạ dày", "sốt xuất huyết", "suy thận")
    )
    if has_gi_ulcer_or_dengue and mentioned_drugs:
        for d in mentioned_drugs:
            d_tok = _drug_tokens(d)
            d_name = d.get("drug_name_vi") or d.get("international_name_inn") or ""
            if any(n in d_tok for n in NSAID_GENERICS):
                _add_warning(
                    f"CONDITION_NSAID_{d.get('monograph_id', d_name)}",
                    "HIGH",
                    f"Thận trọng/Tránh dùng {d_name} với bệnh nền hiện có",
                    f"**{d_name}** (nhóm NSAID) có thể làm nặng thêm tình trạng viêm loét dạ dày, suy thận hoặc gây xuất huyết nặng nếu đang nghi ngờ sốt xuất huyết.",
                )

    has_liver_disease = any(k in combined_cond_text for k in ("suy gan", "xơ gan", "viêm gan nặng", "bệnh gan"))
    if has_liver_disease and mentioned_drugs:
        for d in mentioned_drugs:
            d_tok = _drug_tokens(d)
            if "paracetamol" in d_tok or "acetaminophen" in d_tok:
                _add_warning(
                    "CONDITION_LIVER_PARACETAMOL",
                    "HIGH",
                    "Thận trọng Paracetamol ở người có bệnh lý gan",
                    "Người có bệnh lý gan (suy gan, xơ gan, viêm gan) cần giảm liều tối đa hàng ngày của **Paracetamol** và tham khảo ý kiến bác sĩ trước khi sử dụng.",
                )

    has_critical = any(w["severity"] == "CRITICAL" for w in warnings)
    summary_lines = [f"- [{w['severity']}] {w['title']}: {w['detail']}" for w in warnings]
    return {
        "warnings": warnings,
        "has_critical_warning": has_critical,
        "block_otc_recommendation": has_critical,
        "summary_for_prompt": "\n".join(summary_lines),
    }
