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

# ---------------------------------------------------------------------------
# 2B. DDInter Major Drug-Drug Interaction Table (các cặp tương tác nặng phổ biến tại VN)
# Mỗi mục: (code, nhóm_A_keywords, nhóm_B_keywords, title, detail)
# ---------------------------------------------------------------------------
DDINTER_MAJOR_INTERACTIONS: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str]] = [
    (
        "DDINTER_NITRATE_PDE5",
        ("nitroglycerin", "isosorbid", "nitrat", "imdur", "nitromint"),
        ("sildenafil", "tadalafil", "vardenafil", "viagra", "cialis"),
        "Tương tác CHỐNG CHỈ ĐỊNH TUYỆT ĐỐI: Nitrat + Sildenafil/Tadalafil (DDInter Major)",
        "Phối hợp nhóm Nitrat giãn mạch vành với thuốc ức chế PDE5 (Sildenafil/Tadalafil) gây **tụt huyết áp kịch phát đe dọa tính mạng**. Tuyệt đối không dùng chung.",
    ),
    (
        "DDINTER_MACROLIDE_STATIN",
        ("clarithromycin", "erythromycin"),
        ("simvastatin", "atorvastatin", "lovastatin", "lipitor", "zocor"),
        "Tương tác nặng: Kháng sinh Macrolid + Statin hạ mỡ máu (DDInter Major)",
        "Clarithromycin/Erythromycin ức chế mạnh CYP3A4 làm tăng vọt nồng độ Statin, gây nguy cơ **tiêu cơ vân cấp và suy thận cấp**. Cần hỏi bác sĩ để tạm ngưng Statin hoặc đổi kháng sinh.",
    ),
    (
        "DDINTER_MACROLIDE_COLCHICIN",
        ("clarithromycin", "erythromycin", "ketoconazol", "itraconazol"),
        ("colchicin", "colchicine"),
        "Tương tác đe dọa tính mạng: Clarithromycin/Azole + Colchicin (DDInter Major)",
        "Phối hợp làm tăng độc tính Colchicin gây **suy tủy, suy đa cơ quan** (đặc biệt ở người suy gan/thận). Chống chỉ định phối hợp.",
    ),
    (
        "DDINTER_ACEI_ARB_POTASSIUM_SPIRO",
        ("enalapril", "lisinopril", "perindopril", "captopril", "losartan", "valsartan", "telmisartan", "irbesartan", "coversyl"),
        ("spironolacton", "spironolactone", "kali clorid", "kaldyum", "bổ sung kali"),
        "Tương tác nặng: Thuốc huyết áp ACEi/ARB + Spironolacton/Kali (DDInter Major)",
        "Dùng chung làm tăng nguy cơ **tăng kali máu nặng gây rối loạn nhịp tim nguy hiểm**. Cần theo dõi sát điện giải đồ theo chỉ định bác sĩ.",
    ),
    (
        "DDINTER_WARFARIN_ANTIMICROBIAL",
        ("warfarin", "acenocoumarol", "sintrom"),
        ("metronidazol", "metronidazole", "fluconazol", "fluconazole", "clarithromycin", "co-trimoxazol", "biseptol", "ciprofloxacin", "amiodaron"),
        "Tương tác nặng: Thuốc chống đông kháng Vitamin K + Kháng sinh/Kháng nấm (DDInter Major)",
        "Phối hợp làm tăng mạnh chỉ số INR và **nguy cơ xuất huyết nặng (xuất huyết tiêu hóa, xuất huyết não)**. Bắt buộc bác sĩ điều chỉnh liều và theo dõi INR.",
    ),
    (
        "DDINTER_RIFAMPICIN_CONTRACEPTIVE_ARV",
        ("rifampicin", "rifampin"),
        ("thuốc tránh thai", "ethinylestradiol", "levonorgestrel", "warfarin", "dolutegravir", "nevirapin", "lopinavir"),
        "Tương tác nặng: Rifampicin làm mất tác dụng thuốc tránh thai / chống đông / ARV (DDInter Major)",
        "Rifampicin cảm ứng mạnh men gan CYP450 làm giảm mạnh nồng độ thuốc dùng kèm (mất tác dụng tránh thai hoặc thất bại điều trị). Cần bác sĩ điều chỉnh phác đồ.",
    ),
    (
        "DDINTER_FQ_CORTICOID",
        ("ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin"),
        ("prednisolon", "methylprednisolon", "medrol", "dexamethason", "betamethason", "corticoid"),
        "Tương tác nặng: Kháng sinh Fluoroquinolon + Corticoid (DDInter Major)",
        "Dùng đồng thời làm tăng rõ rệt nguy cơ **viêm gân và đứt gân Achilles**, đặc biệt ở người lớn tuổi (> 60 tuổi).",
    ),
    (
        "DDINTER_QT_PROLONGATION",
        ("amiodaron", "amiodarone", "haloperidol", "bedaquilin"),
        ("clarithromycin", "erythromycin", "moxifloxacin", "levofloxacin", "ondansetron", "fluconazol"),
        "Tương tác nặng: Phối hợp thuốc kéo dài khoảng QT (DDInter Major)",
        "Tăng nguy cơ **rối loạn nhịp thất xoắn đỉnh (Torsades de Pointes)** đe dọa tính mạng. Chỉ dùng khi có chỉ định và theo dõi ECG của bác sĩ.",
    ),
    (
        "DDINTER_SSRI_SEROTONIN",
        ("fluoxetin", "fluoxetine", "sertralin", "sertraline", "paroxetin", "escitalopram"),
        ("linezolid", "tramadol", "amitriptylin", "sumatriptan"),
        "Tương tác nặng: Nguy cơ Hội chứng Serotonin (DDInter Major)",
        "Phối hợp nhóm thuốc chống trầm cảm SSRI với Linezolid/Tramadol có thể gây **Hội chứng Serotonin** (kích động, sốt cao, cứng cơ, rối loạn nhịp tim).",
    ),
    (
        "DDINTER_METHOTREXATE_NSAID_TMP",
        ("methotrexat", "methotrexate"),
        ("ibuprofen", "diclofenac", "naproxen", "meloxicam", "aspirin", "co-trimoxazol", "biseptol"),
        "Tương tác nặng: Methotrexat + NSAID hoặc Co-trimoxazol (DDInter Major)",
        "Làm giảm thải trừ Methotrexat qua thận, gây **ngộ độc tủy xương, giảm bạch cầu/tiểu cầu nặng và độc gan thận**.",
    ),
    (
        "DDINTER_DIGOXIN_TOXICITY",
        ("digoxin",),
        ("amiodaron", "verapamil", "clarithromycin", "erythromycin", "spironolacton"),
        "Tương tác nặng: Tăng độc tính Digoxin (DDInter Major)",
        "Làm tăng nồng độ Digoxin trong máu gây **ngộ độc tim mạch (nhịp chậm, blốc nhĩ thất, rối loạn thị giác, buồn nôn)**. Cần theo dõi chặt nồng độ thuốc.",
    ),
    (
        "DDINTER_TRIPLE_WHAMMY",
        ("enalapril", "lisinopril", "perindopril", "losartan", "valsartan", "telmisartan", "coversyl"),
        ("furosemid", "hydrochlorothiazid", "indapamid"),
        "Cảnh báo suy thận cấp (Triple Whammy nếu kèm NSAID)",
        "Phối hợp thuốc huyết áp ACEi/ARB + Lợi tiểu + thuốc giảm đau NSAID (Ibuprofen, Diclofenac, Meloxicam...) làm tăng mạnh nguy cơ **tổn thương thận cấp**. Không tự mua NSAID khi đang uống nhóm thuốc này.",
    ),
]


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

    # --- 2B. Kiểm tra bảng tương tác DDInter Major (quét cả thuốc nhận diện được + tên thuốc trong câu hỏi/bệnh nền) ---
    drug_corpus_text = " ".join(
        [combined_cond_text] + [_drug_tokens(d) for d in (mentioned_drugs or [])]
    ).lower()
    has_any_nsaid_in_text = any(n in drug_corpus_text for n in NSAID_GENERICS)
    for code, grp_a, grp_b, title, detail in DDINTER_MAJOR_INTERACTIONS:
        hit_a = any(re.search(rf"\b{re.escape(k)}\b", drug_corpus_text) for k in grp_a)
        hit_b = any(re.search(rf"\b{re.escape(k)}\b", drug_corpus_text) for k in grp_b)
        if code == "DDINTER_TRIPLE_WHAMMY":
            if hit_a and hit_b and has_any_nsaid_in_text:
                _add_warning(code, "CRITICAL", title, detail)
        elif hit_a and hit_b:
            _add_warning(code, "CRITICAL", title, detail)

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


# ---------------------------------------------------------------------------
# 3. Context Contradiction Detector (Profile vs Query & Multi-turn History)
# ---------------------------------------------------------------------------
def detect_context_contradictions(
    query_text: str,
    user_profile: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    """Phát hiện thông tin mâu thuẫn giữa Hồ sơ cá nhân, câu hỏi hiện tại và lịch sử hội thoại."""
    contradictions: List[Dict[str, str]] = []
    q_low = (query_text or "").lower()
    prof = user_profile if (user_profile and not user_profile.get("skipped_profile")) else {}
    gender = (prof.get("gender") or "").strip().lower()
    age = prof.get("age")

    # 1. Mâu thuẫn giới tính Nam vs thai kỳ / sản phụ khoa
    is_asking_self_preg = bool(
        re.search(r"\b(tôi|mình|em)\s+(?:đang\s+)?(mang\s+thai|có\s+thai|mang\s+bầu|cho\s+con\s+bú|đau\s+bụng\s+kinh)\b", q_low)
    )
    if gender == "nam" and is_asking_self_preg:
        contradictions.append({
            "code": "CONTRADICTION_GENDER_PREGNANCY",
            "detail": "Hồ sơ cá nhân đang ghi giới tính **Nam**, nhưng câu hỏi đề cập tình trạng mang thai/sản phụ khoa của bản thân. Bạn đang hỏi cho người thân hay cần cập nhật lại hồ sơ?",
        })

    # 2. Mâu thuẫn tuổi trẻ em < 12 nhưng hỏi mang thai bản thân
    if isinstance(age, (int, float)) and age < 12 and is_asking_self_preg:
        contradictions.append({
            "code": "CONTRADICTION_AGE_PREGNANCY",
            "detail": f"Hồ sơ cá nhân đang ghi tuổi **{int(age)}**, không khớp với tình trạng mang thai. Vui lòng xác nhận lại đối tượng người bệnh.",
        })

    # 3. Mâu thuẫn giữa lịch sử chat và câu hiện tại (vd lượt trước nói "không sốt" nhưng lượt sau nói "sốt 39 độ")
    if history:
        prev_user_texts = " ".join(
            str(m.get("content", "")).lower()
            for m in history
            if (m.get("role") == "user")
        )
        if re.search(r"\b(không|chưa)\s+(?:bị\s+)?sốt\b", prev_user_texts) and re.search(
            r"\bsốt\s*(?:cao|nhẹ|vừa|\d{2})", q_low
        ):
            contradictions.append({
                "code": "CONTRADICTION_FEVER_HISTORY",
                "detail": "Trước đó bạn ghi nhận **không sốt**, hiện tại lại báo **có sốt**. Vui lòng xác nhận sốt mới xuất hiện gần đây hay đo lại nhiệt độ chính xác để phân độ an toàn.",
            })

    return contradictions


# ---------------------------------------------------------------------------
# 4. Standardized Emergency Severity Index (ESI 1–5) Triage Classifier
# ---------------------------------------------------------------------------
ESI_LEVEL_METADATA: Dict[int, Dict[str, str]] = {
    1: {
        "label": "ESI-1 (Cấp cứu hồi sức ngay lập tức)",
        "action": "GỌI CẤP CỨU 115 HOẶC ĐẾN PHÒNG CẤP CỨU NGAY LẬP TỨC",
    },
    2: {
        "label": "ESI-2 (Nguy cơ cao — Cần xử trí khẩn)",
        "action": "KHÔNG tự ý dùng thuốc nguy cơ; đến cơ sở y tế khám khẩn trong hôm nay",
    },
    3: {
        "label": "ESI-3 (Cần khám bác sĩ sớm / Cần đánh giá lâm sàng)",
        "action": "Đặt lịch khám bác sĩ chuyên khoa sớm (trong 24–48 giờ); không tự mua thuốc kê đơn",
    },
    4: {
        "label": "ESI-4 (Mức độ nhẹ — Ngoại trú / Tự chăm sóc OTC an toàn)",
        "action": "Theo dõi tại nhà và cân nhắc thuốc OTC hợp lệ theo đúng liều; đi khám nếu không đỡ sau 48–72 giờ",
    },
    5: {
        "label": "ESI-5 (Thông tin y khoa chung / Giao tiếp)",
        "action": "Cung cấp thông tin tham khảo chuẩn Bộ Y tế",
    },
}


def classify_esi_level(
    query_text: str,
    red_flag_res: Dict[str, Any],
    drug_res: Dict[str, Any],
    clinical_safety: Dict[str, Any],
    opqrst_clarification: Dict[str, Any],
    user_profile: Optional[Dict[str, Any]] = None,
    is_chitchat: bool = False,
) -> Dict[str, Any]:
    """
    Phân độ ưu tiên lâm sàng xác định theo thang chuẩn quốc tế ESI (Emergency Severity Index, 1–5).
    Ưu tiên an toàn tuyệt đối (Zero Critical Under-triage ở ESI-1 & ESI-2).
    """
    q_low = (query_text or "").lower()
    reasons: List[str] = []

    # ESI-1: Cờ đỏ cấp cứu đe dọa tính mạng
    if red_flag_res.get("is_emergency"):
        rule_name = red_flag_res.get("title_vi") or red_flag_res.get("rule_id") or "Dấu hiệu cờ đỏ cấp cứu"
        reasons.append(f"Kích hoạt quy tắc cấp cứu Tầng 5: {rule_name}")
        level = 1
    elif is_chitchat:
        reasons.append("Hội thoại chào hỏi / cảm ơn không có triệu chứng lâm sàng")
        level = 5
    else:
        # ESI-2: Nguy cơ cao (tương tác nặng DDInter, dị ứng chéo, quá liều kép, thai kỳ/nhi khoa nguy cơ cao, sốt cao >= 39°C, SXH cảnh báo)
        is_high_risk = False
        if clinical_safety.get("has_critical_warning"):
            is_high_risk = True
            reasons.append("Phát hiện cảnh báo an toàn thuốc mức CRITICAL (tương tác DDInter Major / dị ứng chéo / chống chỉ định thai kỳ-trẻ em)")
        if drug_res.get("has_double_dosing"):
            is_high_risk = True
            reasons.append("Nguy cơ quá liều kép (Double-Dosing) nhiều biệt dược cùng hoạt chất")
        if re.search(r"sốt\s*(?:cao\s*)?(?:trên\s*)?(?:39|40|41)(?:[.,]\d)?", q_low):
            is_high_risk = True
            reasons.append("Sốt cao ≥ 39°C cần theo dõi sát và đánh giá y tế sớm")
        if "sốt xuất huyết" in q_low and any(k in q_low for k in ("ibuprofen", "aspirin", "diclofenac", "đau bụng", "nôn nhiều", "chảy máu")):
            is_high_risk = True
            reasons.append("Sốt xuất huyết có dấu hiệu cảnh báo hoặc nguy cơ xuất huyết do NSAID")
        if drug_res.get("profile_safety_warnings") and not is_high_risk:
            is_high_risk = True
            reasons.append("Thuốc đề cập có chống chỉ định/thận trọng mức cao với bệnh nền hoặc hồ sơ hiện tại")

        if is_high_risk:
            level = 2
        else:
            # ESI-3: Cần khám bác sĩ / không tự ý dùng thuốc kê đơn / triệu chứng kéo dài / thiếu thông tin cần hỏi rõ
            needs_clinic = False
            if drug_res.get("has_etc_drug"):
                needs_clinic = True
                reasons.append("Đề cập thuốc kê đơn bắt buộc (ETC) cần bác sĩ thăm khám & chỉ định")
            if re.search(r"(?:[3-9]|\d{2})\s*ngày|trên\s*1\s*tuần|kéo\s*dài|mạn\s*tính", q_low):
                needs_clinic = True
                reasons.append("Triệu chứng kéo dài ≥ 3 ngày cần đánh giá lâm sàng")
            is_mild_or_otc = bool(re.search(r"\bnhẹ\b", q_low)) or bool(drug_res.get("has_otc_drug"))
            if opqrst_clarification.get("needs_clarification") and not is_mild_or_otc:
                needs_clinic = True
                reasons.append("Mô tả triệu chứng mơ hồ, chưa đủ thông tin OPQRST — ưu tiên hỏi làm rõ")

            if needs_clinic:
                level = 3
            else:
                # Phân biệt ESI-4 (triệu chứng nhẹ / hỏi thuốc OTC an toàn) vs ESI-5 (hỏi kiến thức/định nghĩa thuần túy)
                is_pure_info = bool(re.search(r"(là\s+gì|nguyên\s+nhân\s+gây|cơ\s+chế|định\s+nghĩa|theo\s+hướng\s+dẫn)", q_low)) and not drug_res.get("has_otc_drug")
                if is_pure_info:
                    reasons.append("Câu hỏi tra cứu kiến thức y khoa thuần túy")
                    level = 5
                else:
                    reasons.append("Triệu chứng mức độ nhẹ, không có cờ đỏ và không có chống chỉ định nặng")
                    level = 4

    meta = ESI_LEVEL_METADATA[level]
    return {
        "esi_level": level,
        "esi_label": meta["label"],
        "recommended_action": meta["action"],
        "rationale": reasons,
    }
