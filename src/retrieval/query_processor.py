import os
import re
import json
from typing import Dict, List, Any, Optional

from src.config import (
    TIER1_CIRCULAR07_MAP_JSON,
    TIER2_FORMULARY_JSON,
    TIER4_OPQRST_BANK_JSON,
    TIER4_RISK_MATRIX_JSON,
    TIER5_RED_FLAG_JSON,
)
from src.retrieval.clinical_safety import (
    classify_esi_level,
    detect_context_contradictions,
    evaluate_clinical_safety,
    smart_extract_clinical_section,
)

# ==============================================================================
# 1. ÁNH XẠ BIỆT DƯỢC PHỔ BIẾN TẠI VIỆT NAM -> HOẠT CHẤT CHUẨN (DÙNG CHUNG)
# ==============================================================================
BRAND_TO_GENERIC_ALIASES: Dict[str, str] = {
    "panadol": "paracetamol",
    "hapacol": "paracetamol",
    "efferalgan": "paracetamol",
    "tylenol": "paracetamol",
    "pamin": "paracetamol",
    "decolgen": "paracetamol",
    "tiffy": "paracetamol",
    "paracetamol": "paracetamol",
    "acetaminophen": "paracetamol",
    "smecta": "diosmectit",
    "oresol": "oresol",
    "hydrite": "oresol",
    "phosphalugel": "nhôm phosphat",
    "gaviscon": "alginat",
    "maalox": "nhôm hydroxyd",
    "yumangel": "almagat",
    "clarityne": "loratadin",
    "telfast": "fexofenadin",
    "aerius": "desloratadin",
    "zyrtec": "cetirizin",
    "chlorpheniramin": "clorpheniramin",
    "augmentin": "amoxicilin",
    "clamoxyl": "amoxicilin",
    "zinnat": "cefuroxim",
    "klacid": "clarithromycin",
    "zithromax": "azithromycin",
    "flagyl": "metronidazol",
    "biseptol": "co-trimoxazol",
    "voltaren": "diclofenac",
    "mobic": "meloxicam",
    "advil": "ibuprofen",
    "brufen": "ibuprofen",
    "nurofen": "ibuprofen",
    "nexium": "esomeprazol",
    "losec": "omeprazol",
    "motilium": "domperidon",
    "imodium": "loperamid",
    "glucophage": "metformin",
    "amlor": "amlodipin",
    "concor": "bisoprolol",
    "lipitor": "atorvastatin",
    "crestor": "rosuvastatin",
    "nizoral": "ketoconazol",
    "canesten": "clotrimazol",
    "ventolin": "salbutamol",
    "acemuc": "acetylcystein",
    "bisolvon": "bromhexin",
    "mucosolvan": "ambroxol",
}

# Hậu tố muối dược dụng phổ biến trong Dược thư Quốc gia 2018 (để tách tên hoạt chất gốc khi dựng chỉ mục)
PHARMA_SALT_SUFFIX_RE = re.compile(
    r"\s+(?:citrat|citrate|hydroclorid|hydrochloride|natri|sodium|kali|potassium|calci|calcium|"
    r"maleat|maleate|tartrat|tartrate|sulfat|sulfate|phosphat|phosphate|acetat|acetate|"
    r"fumarat|fumarate|mesylat|mesylate|besylat|besylate|succinat|succinate|bromid|bromide|"
    r"clorid|chloride|nitrat|nitrate|dipropionat|valerat|propionat|monohydrat|trihydrat)\b.*$",
    re.I,
)

# Mệnh đề chỉ định thuốc nền trong câu hỏi tương tác (vd "đang dùng Nitroglycerin trị đau thắt ngực, uống thêm Sildenafil...")
MEDICATION_INDICATION_CLAUSE_RE = re.compile(
    r"(?:đang\s+)?(?:dùng|uống|sử\s+dụng)\s+[^,.;!?]{1,40}\s+(?:để\s+)?(?:trị|chữa|điều\s+trị|phòng)\s+"
    r"(?:đau\s+thắt\s+ngực|co\s+giật|đột\s+quỵ|khó\s+thở|suy\s+tim)",
    re.I,
)

# ==============================================================================
# 2. BỘ PHÂN TÍCH PHẠM VI PHỦ ĐỊNH (NegEx Scope Parser) — CHỐNG XÓA NHẦM CỜ ĐỎ
# ==============================================================================
# Các cụm chứa "không" nhưng mang nghĩa KHẲNG ĐỊNH hoặc NẶNG HƠN (tuyệt đối không xóa!)
NON_NEGATION_PROTECT_PATTERNS = [
    (r"\bkhông\s+chỉ\b", "cũng có"),
    (r"\bkhông\s+những\b", "cũng có"),
    (r"\bkhông\s+ngừng\b", "liên tục"),
    (r"\bkhông\s+dứt\b", "liên tục"),
    (r"\bkhông\s+giảm\b", "dai dẳng"),
    (r"\bkhông\s+đỡ\b", "dai dẳng"),
    (r"\bkhông\s+hạ\b", "kéo dài"),
]

# Từ khóa triệu chứng cờ đỏ có thể bị phủ định trong phạm vi 1 mệnh đề con
RED_FLAG_NEGATABLE_TERMS = (
    r"đau\s+thắt\s+ngực|đau\s+ngực|tức\s+ngực|khó\s+thở|tím\s+tái|méo\s+miệng|yếu\s+liệt|liệt|"
    r"nói\s+ngọng|co\s+giật|hôn\s+mê|lơ\s+mơ|bất\s+tỉnh|nôn\s+ra\s+máu|ói\s+ra\s+máu|"
    r"đi\s+ngoài\s+phân\s+đen|đi\s+cầu\s+phân\s+đen|phân\s+đen|khái\s+huyết|ho\s+ra\s+máu|"
    r"sưng\s+môi|phù\s+lưỡi|ra\s+máu\s+âm\s+đạo|chảy\s+máu\s+âm\s+đạo|bỏ\s+bú|rút\s+lõm\s+lồng\s+ngực|"
    r"tụt\s+huyết\s+áp|vô\s+niệu|bí\s+tiểu|uống\s+quá\s+liều|muốn\s+tự\s+tử|ý\s+định\s+tự\s+sát"
)

CLAUSE_SPLIT_REGEX = re.compile(
    r"(?:[,;.\n!?]+|\b(?:nhưng\s+mà|nhưng|tuy\s+nhiên|mà\s+còn|mà\s+lại|trái\s+lại)\b)",
    re.I,
)

NEGATION_IN_CLAUSE_REGEX = re.compile(
    rf"\b(không|chưa|chẳng)\s+(?:hề\s+)?(?:bị\s+|có\s+|thấy\s+|kèm\s+|xuất\s+hiện\s+)?({RED_FLAG_NEGATABLE_TERMS})",
    re.I,
)


# Câu hỏi kiến thức thuần túy ("đột quỵ là gì", "đau thắt ngực có nghĩa là gì") -> không báo nhầm cấp cứu 115
INFORMATIONAL_DEFINITION_REGEX = re.compile(
    r"^\s*(?:bệnh\s+|chứng\s+|tình\s+trạng\s+|triệu\s+chứng\s+)?[^?!.]{2,60}"
    r"\b(là\s+gì|có\s+nghĩa\s+là\s+gì|được\s+hiểu\s+như\s+thế\s+nào|khái\s+niệm|định\s+nghĩa)\s*[?.!]*\s*$",
    re.I,
)


def strip_negated_red_flags_scoped(text: str) -> str:
    """
    NegEx Scope Parser:
      1. Bảo vệ cụm khẳng định ('không chỉ đau ngực', 'không ngừng chảy máu'...).
      2. Tách mệnh đề theo dấu câu và liên từ chuyển ý ('nhưng', 'tuy nhiên', 'mà còn').
      3. Chỉ xóa triệu chứng cờ đỏ nằm trong phạm vi phủ định của đúng mệnh đề con đó.
    """
    if not text:
        return ""
    protected = text
    for pat, repl in NON_NEGATION_PROTECT_PATTERNS:
        protected = re.sub(pat, repl, protected, flags=re.I)

    clauses = CLAUSE_SPLIT_REGEX.split(protected)
    cleaned_clauses = []
    for cl in clauses:
        cl_s = cl.strip()
        if not cl_s:
            continue
        # Áp dụng xóa lặp trong mệnh đề con cho trường hợp "không sốt, không co giật"
        cl_clean = NEGATION_IN_CLAUSE_REGEX.sub(" [NEGATED_SYMPTOM] ", cl_s)
        cleaned_clauses.append(cl_clean)
    return " , ".join(cleaned_clauses)


# ==============================================================================
# 3. CHUẨN HÓA TIẾNG VIỆT KHÔNG DẤU & ÁNH XẠ ĐỜI THƯỜNG -> Y KHOA (MRD-RAG)
# ==============================================================================
UNSIGNED_VI_MAP = [
    (r"\bcam cum\b", "cảm cúm"),
    (r"\bphai lam sao\b", "phải làm sao"),
    (r"\blam sao\b", "làm sao"),
    (r"\bdau bung\b", "đau bụng"),
    (r"\bdau thuong vi\b", "đau thượng vị"),
    (r"\bdau dau\b", "đau đầu"),
    (r"\bnhuc dau\b", "nhức đầu"),
    (r"\bdau tuc nguc\b", "đau tức ngực"),
    (r"\bdau nguc\b", "đau ngực"),
    (r"\btuc nguc\b", "tức ngực"),
    (r"\bdau that nguc\b", "đau thắt ngực"),
    (r"\bdu doi\b", "dữ dội"),
    (r"\bmo hoi\b", "mồ hôi"),
    (r"\bsau lung\b", "sau lưng"),
    (r"\bcanh tay trai\b", "cánh tay trái"),
    (r"\bkho tho\b", "khó thở"),
    (r"\bkhong tho duoc\b", "không thở được khó thở"),
    (r"\bkhong tho noi\b", "không thở nổi"),
    (r"\btho doc\b", "thở dốc"),
    (r"\btim tai\b", "tím tái"),
    (r"\bsot cao\b", "sốt cao"),
    (r"\bsot nhe\b", "sốt nhẹ"),
    (r"\bsot xuat huyet\b", "sốt xuất huyết"),
    (r"\btieu chay\b", "tiêu chảy"),
    (r"\bdi ngoai ra\b", "đi ngoài ra"),
    (r"\bmau tuoi\b", "máu tươi"),
    (r"\bmau cuc den\b", "máu cục đen"),
    (r"\bnhua duong\b", "nhựa đường"),
    (r"\bnon ra mau\b", "nôn ra máu"),
    (r"\bho ra mau\b", "ho ra máu"),
    (r"\bho khan\b", "ho khan"),
    (r"\bho co dom\b", "ho có đờm"),
    (r"\bdau hong\b", "đau họng"),
    (r"\bviem hong\b", "viêm họng"),
    (r"\bphan den\b", "phân đen"),
    (r"\bchay mau am dao\b", "chảy máu âm đạo"),
    (r"\bco giat\b", "co giật"),
    (r"\bmeo mieng\b", "méo miệng"),
    (r"\bmieng meo\b", "miệng méo"),
    (r"\bnoi ngong\b", "nói ngọng"),
    (r"\bbat tinh\b", "bất tỉnh"),
    (r"\bngat xiu\b", "ngất xỉu"),
    (r"\bxiu xuong\b", "xỉu xuống"),
    (r"\bbuon non\b", "buồn nôn"),
    (r"\bchong mat\b", "chóng mặt"),
    (r"\bnoi me day\b", "nổi mề đay"),
    (r"\bo chua\b", "ợ chua"),
    (r"\btrao nguoc\b", "trào ngược"),
    (r"\buong qua lieu\b", "uống quá liều"),
    (r"\bbi tieu\b", "bí tiểu"),
    (r"\buong thuoc gi\b", "uống thuốc gì"),
    (r"\bthuoc gi\b", "thuốc gì"),
    (r"\btre em\b", "trẻ em"),
    (r"\bmang thai\b", "mang thai"),
    (r"\bcho con bu\b", "cho con bú"),
    (r"\btang huyet ap\b", "tăng huyết áp"),
    (r"\bdai thao duong\b", "đái tháo đường"),
    (r"\btieu duong\b", "tiểu đường"),
    (r"\bchong chi dinh\b", "chống chỉ định"),
]

# Ánh xạ thuật ngữ đời thường -> cụm từ lâm sàng CHỈ dùng mở rộng truy hồi (MRD-RAG Dual-View)
COLLOQUIAL_TO_CLINICAL_HINTS = [
    (r"\b(nóng\s+rát\s+ngực|nóng\s+rát\s+sau\s+xương\s+ức|ợ\s+chua|ợ\s+nóng|trào\s+ngược)\b", "trào ngược dạ dày thực quản GERD"),
    (r"\b(đau\s+bao\s+tử|xót\s+ruột|đau\s+vùng\s+thượng\s+vị|đầy\s+hơi\s+khó\s+tiêu)\b", "viêm loét dạ dày tá tràng khó tiêu"),
    (r"\b(đi\s+ngoài\s+phân\s+lỏng|đi\s+cầu\s+lỏng|tào\s+tháo\s+đuổi)\b", "tiêu chảy cấp bù nước điện giải oresol"),
    (r"\b(nổi\s+mề\s+đay|nổi\s+mẩn\s+đỏ\s+ngứa|dị\s+ứng\s+ngứa)\b", "mày đay dị ứng kháng histamin"),
    (r"\b(đau\s+nửa\s+đầu|nhức\s+đầu\s+căng\s+thẳng)\b", "đau đầu migraine căng cơ"),
    (r"\b(nghẹt\s+mũi|chảy\s+nước\s+mũi|sổ\s+mũi|hắt\s+hơi)\b", "viêm mũi họng cấp cảm lạnh"),
    (r"\b(đau\s+nhức\s+xương\s+khớp|mỏi\s+lưng|đau\s+vai\s+gáy)\b", "đau cơ xương khớp cột sống"),
]

# Câu xã giao / xác nhận ngắn (Rule-based Gating từ MRD-RAG: bỏ qua retrieval thừa)
CHITCHAT_ACK_REGEX = re.compile(
    r"^\s*(?:xin\s+chào|chào(?:\s+(?:bạn|bác\s+sĩ|bot|ai|em|anh|chị|ạ|nhé))*|hello|hi|hey|"
    r"cảm\s+ơn(?:\s+(?:bạn|rất\s+nhiều|nhiều|lắm|ạ|nhé|nha|bác\s+sĩ))*|thanks?(?:\s+you)?|"
    r"ok(?:e|ay)?|dạ(?:\s+(?:vâng|rõ|cảm\s+ơn|ạ))*|vâng|rõ\s+rồi|hiểu\s+rồi|tạm\s+biệt|bye)\s*[!.?]*\s*$",
    re.I,
)

# Nhóm thuốc NSAIDs cần cảnh báo tự động theo hồ sơ (thai kỳ, loét dạ dày, sốt xuất huyết, suy thận)
NSAID_INN_KEYWORDS = ("ibuprofen", "diclofenac", "aspirin", "meloxicam", "naproxen", "celecoxib", "ketoprofen", "piroxicam")


def normalize_unsigned_vietnamese(text: str) -> str:
    """Chuẩn hóa nhẹ các cụm từ y tế phổ biến khi người dùng gõ không dấu mà KHÔNG thêm bất kỳ triệu chứng mới nào."""
    out = text
    for pat, repl in UNSIGNED_VI_MAP:
        out = re.sub(pat, repl, out, flags=re.I)
    return out


def build_clinical_retrieval_query(normalized_query: str, user_profile: Optional[Dict[str, Any]] = None) -> str:
    """Mở rộng truy vấn phục vụ riêng cho bước Hybrid Retrieval (MRD-RAG Colloquial->Clinical + Profile)."""
    parts = [normalized_query]
    q_low = normalized_query.lower()
    for pat, clinical_hint in COLLOQUIAL_TO_CLINICAL_HINTS:
        if re.search(pat, q_low, re.I):
            parts.append(clinical_hint)

    if user_profile and not user_profile.get("skipped_profile"):
        age = user_profile.get("age")
        if isinstance(age, (int, float)) and age <= 12:
            parts.append("trẻ em nhi khoa")
        preg = (user_profile.get("pregnancy_status") or "").strip().lower()
        if preg and preg not in ("không", "khong", "none"):
            parts.append(preg)
        cond = (user_profile.get("underlying_conditions") or "").strip()
        if cond:
            parts.append(cond)
    return " | ".join(parts)


class QueryProcessor:
    """
    Bộ Xử lý Câu hỏi Đầu vào Đa tầng (HealthTriage AI v2):
      0. Rule-based Gating (MRD-RAG): nhận diện câu xã giao/xác nhận ngắn (0ms).
      1. Quét Cờ đỏ Cấp cứu 115 (Tầng 5) kèm NegEx Scope Parser.
      2. Nhận diện Hoạt chất / Biệt dược (Full Brand Aliases), kiểm tra OTC vs. ETC,
         phát hiện Quá liều kép (Double-Dosing) & Cảnh báo chống chỉ định theo Hồ sơ bệnh nhân.
      3. Phân nhóm Triệu chứng OPQRST (Tầng 4) & đánh giá nhu cầu hỏi làm rõ (BODHI Humble AI).
    """

    def __init__(self):
        self.tier2_monographs: List[Dict[str, Any]] = self._load_json(TIER2_FORMULARY_JSON, [])
        self.tier4_opqrst_bank: List[Dict[str, Any]] = self._load_json(TIER4_OPQRST_BANK_JSON, [])
        self.tier4_risk_matrix: Dict[str, Any] = self._load_json(TIER4_RISK_MATRIX_JSON, {})
        self.tier5_red_flags: List[Dict[str, Any]] = self._load_json(TIER5_RED_FLAG_JSON, [])

        # Xây dựng chỉ mục tra cứu nhanh tên hoạt chất & biệt dược trực tiếp từ 684 chuyên luận Dược thư QG 2018
        _NON_DRUG_PAREN_STOP = {
            "oral", "topical", "systemic", "injection", "ophthalmic", "nasal",
            "rectal", "inhaled", "vaginal", "external", "parenteral", "dental",
        }
        self.drug_lookup_map: Dict[str, Dict[str, Any]] = {}
        for m in self.tier2_monographs:
            raw_fields = [
                ("vi", m.get("drug_name_vi", "") or ""),
                ("inn", m.get("international_name_inn", "") or ""),
                ("alias", m.get("alias_name", "") or ""),
            ]
            cand_names: List[str] = []
            for field_kind, rf in raw_fields:
                base_nm = re.sub(r"\(.*?\)", "", rf).strip().lower()
                names_to_add = [base_nm] if base_nm else []
                # Chỉ lấy tên đồng nghĩa trong ngoặc đơn từ tên quốc tế INN thuần ASCII (vd: "Glyceryl trinitrate (Nitroglycerin)")
                # để tránh lấy nhầm đường dùng tiếng Việt trong ngoặc như "TRETINOIN (UỐNG)"
                if field_kind == "inn":
                    for p in re.findall(r"\(([^()]{5,35})\)", rf):
                        p_low = p.strip().lower()
                        if re.fullmatch(r"[a-z][a-z0-9\-\s]{4,34}", p_low) and p_low not in _NON_DRUG_PAREN_STOP:
                            names_to_add.append(p_low)
                for nm in names_to_add:
                    cand_names.append(nm)
                    # Tách thêm hoạt chất gốc không kèm muối dược dụng (vd: "sildenafil citrat" -> "sildenafil")
                    salt_stripped = PHARMA_SALT_SUFFIX_RE.sub("", nm).strip()
                    if salt_stripped and salt_stripped != nm and len(salt_stripped) >= 5:
                        cand_names.append(salt_stripped)
            for nm in cand_names:
                if len(nm) >= 4 and not nm.startswith(("các ", "thuốc ", "dung dịch", "vắc xin", "huyết thanh")):
                    self.drug_lookup_map.setdefault(nm, m)
            for brand in m.get("otc_brand_examples", [])[:15]:
                b_clean = re.split(r"[\d\(]", brand)[0].strip().lower()
                if len(b_clean) >= 5 and b_clean not in self.drug_lookup_map:
                    self.drug_lookup_map[b_clean] = m

        # Nạp Danh mục thuốc không kê đơn chính thức (Thông tư 07/2017/TT-BYT) để áp dụng quy tắc pháp lý:
        # Thuốc không thuộc Danh mục OTC Thông tư 07 -> mặc định là thuốc kê đơn (ETC)
        c07_data = self._load_json(TIER1_CIRCULAR07_MAP_JSON, {})
        self.circular07_otc_generics: set = set()
        if isinstance(c07_data, dict):
            for k in c07_data.keys():
                self.circular07_otc_generics.add(str(k).strip().lower())
            for v in c07_data.values():
                if isinstance(v, str):
                    self.circular07_otc_generics.add(v.strip().lower())
                elif isinstance(v, list):
                    for x in v:
                        self.circular07_otc_generics.add(str(x).strip().lower())
        elif isinstance(c07_data, list):
            for item in c07_data:
                if isinstance(item, dict):
                    for fk in ("hoat_chat", "ingredient", "inn", "generic_name", "name"):
                        if item.get(fk):
                            self.circular07_otc_generics.add(str(item[fk]).strip().lower())
                else:
                    self.circular07_otc_generics.add(str(item).strip().lower())

        # Nối bảng biệt dược phổ biến tại VN với chuyên luận Dược thư 2018; nếu chưa có chuyên luận trong Dược thư 2018
        # thì đối chiếu Danh mục OTC Thông tư 07/2017/TT-BYT (không có trong danh mục OTC -> mặc định ETC theo luật)
        self.unmonographed_non_otc_aliases: Dict[str, str] = {}
        for brand_key, generic_val in BRAND_TO_GENERIC_ALIASES.items():
            if brand_key in self.drug_lookup_map:
                continue
            target_mono = self.drug_lookup_map.get(generic_val)
            if target_mono is None:
                for m in self.tier2_monographs:
                    n_vi = (m.get("drug_name_vi") or "").lower()
                    n_inn = (m.get("international_name_inn") or "").lower()
                    if generic_val in n_vi or generic_val in n_inn:
                        target_mono = m
                        break
            if target_mono is not None:
                self.drug_lookup_map[brand_key] = target_mono
            elif not any(generic_val in otc_g for otc_g in self.circular07_otc_generics):
                self.unmonographed_non_otc_aliases[brand_key] = generic_val
                self.unmonographed_non_otc_aliases[generic_val] = generic_val

        sorted_drug_keys = sorted(self.drug_lookup_map.keys(), key=len, reverse=True)
        if sorted_drug_keys:
            self.drug_regex = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted_drug_keys) + r")\b", re.I)
        else:
            self.drug_regex = None

    @staticmethod
    def _load_json(path, default_val):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return default_val

    @staticmethod
    def is_chitchat_or_ack(text: str) -> bool:
        """Rule-based Gating (MRD-RAG): bỏ qua truy hồi nếu câu chỉ là xã giao / cảm ơn ngắn."""
        return bool(CHITCHAT_ACK_REGEX.match((text or "").strip()))

    def check_red_flags(self, user_query: str) -> Dict[str, Any]:
        """Kiểm tra Tầng 5 (Red-Flag Emergency 115) sau khi lọc câu hỏi định nghĩa thuần túy & NegEx Scope."""
        if INFORMATIONAL_DEFINITION_REGEX.match((user_query or "").strip()):
            return {"is_emergency": False, "triage_level": None, "block_all_otc": False}
        cleaned_text = strip_negated_red_flags_scoped(user_query)
        # Không báo giả cấp cứu 115 khi triệu chứng chỉ là mục đích điều trị của thuốc nền trong câu hỏi tương tác thuốc
        if re.search(r"(uống\s+thêm|uống\s+chung|dùng\s+chung|phối\s+hợp|kết\s+hợp|tương\s+tác)", cleaned_text, re.I):
            cleaned_text = MEDICATION_INDICATION_CLAUSE_RE.sub(" ", cleaned_text)
        triggered = []
        for rule in self.tier5_red_flags:
            for pat in rule.get("trigger_regex_patterns", []):
                if re.search(pat, cleaned_text, re.I):
                    triggered.append(rule)
                    break

        if triggered:
            top_rule = triggered[0]
            return {
                "is_emergency": True,
                "triage_level": "LEVEL_1_EMERGENCY_115",
                "block_all_otc": True,
                "rule_id": top_rule["rule_id"],
                "clinical_group": top_rule["clinical_group"],
                "clinical_name": top_rule["clinical_name"],
                "standard_signs_display": top_rule.get("standard_signs_display", []),
                "immediate_action_vi": top_rule["immediate_action_vi"],
                "supporting_tier3_evidence": top_rule.get("supporting_tier3_evidence", []),
            }
        return {"is_emergency": False, "triage_level": None, "block_all_otc": False}

    def detect_and_check_drugs(
        self,
        user_query: str,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Phát hiện tên thuốc/biệt dược trong câu hỏi:
          - Kiểm tra quy chế OTC vs. ETC (Tầng 1 & Tầng 2).
          - Phát hiện Quá liều kép (Double-Dosing) khi người dùng nhắc >= 2 biệt dược cùng hoạt chất.
          - Kiểm tra cảnh báo chống chỉ định theo hồ sơ bệnh nhân (thai kỳ, loét dạ dày, suy thận, sốt xuất huyết).
        """
        if not self.drug_regex:
            return {
                "mentioned_drugs": [],
                "has_etc_drug": False,
                "has_otc_drug": False,
                "has_double_dosing": False,
                "double_dosing_warnings": [],
                "profile_safety_warnings": [],
            }

        matches = self.drug_regex.findall(user_query)
        grouped_by_mono: Dict[str, Dict[str, Any]] = {}
        order_ids: List[str] = []

        for m_str in matches:
            term_low = m_str.strip().lower()
            mono = self.drug_lookup_map.get(term_low)
            if not mono:
                continue
            mid = mono["monograph_id"]
            if mid not in grouped_by_mono:
                grouped_by_mono[mid] = {"mono": mono, "matched_terms": []}
                order_ids.append(mid)
            if term_low not in [t.lower() for t in grouped_by_mono[mid]["matched_terms"]]:
                grouped_by_mono[mid]["matched_terms"].append(m_str.strip())

        detected = []
        double_dosing_warnings = []
        profile_safety_warnings = []
        has_etc = False
        has_otc = False

        # Ngữ cảnh hồ sơ để kiểm tra cảnh báo đặc biệt
        q_low = user_query.lower()
        prof_str = ""
        is_pregnant = False
        is_child = False
        if user_profile and not user_profile.get("skipped_profile"):
            preg = (user_profile.get("pregnancy_status") or "").lower()
            cond = (user_profile.get("underlying_conditions") or "").lower()
            age = user_profile.get("age")
            is_pregnant = any(k in preg for k in ("mang thai", "bầu", "thai")) or any(
                k in q_low for k in ("mang thai", "có bầu", "bà bầu", "thai kỳ")
            )
            is_child = (isinstance(age, (int, float)) and age < 12) or bool(
                re.search(r"\b(bé|trẻ\s+em|trẻ\s+nhỏ|sơ\s+sinh|\d+\s+tháng\s+tuổi)\b", q_low)
            )
            prof_str = f"{preg} {cond} {q_low}"
        else:
            is_pregnant = any(k in q_low for k in ("mang thai", "có bầu", "bà bầu", "thai kỳ"))
            prof_str = q_low

        has_dengue = "sốt xuất huyết" in prof_str
        has_ulcer_or_kidney = any(k in prof_str for k in ("loét dạ dày", "viêm loét dạ dày", "xuất huyết tiêu hóa", "suy thận"))

        for mid in order_ids:
            entry = grouped_by_mono[mid]
            mono = entry["mono"]
            matched_terms = entry["matched_terms"]
            status = mono.get("prescription_status", "ETC")
            if status == "ETC":
                has_etc = True
            else:
                has_otc = True

            # Kiểm tra Double-Dosing (>= 2 tên biệt dược/chế phẩm khác nhau trỏ về cùng 1 hoạt chất)
            if len(matched_terms) >= 2:
                brands_joined = " + ".join(matched_terms)
                double_dosing_warnings.append({
                    "monograph_id": mid,
                    "drug_name_vi": mono["drug_name_vi"],
                    "international_name_inn": mono.get("international_name_inn", ""),
                    "matched_brands": matched_terms,
                    "warning_vi": (
                        f"CẢNH BÁO QUÁ LIỀU KÉP (DOUBLE-DOSING): Các thuốc bạn nhắc tới ({brands_joined}) "
                        f"đều chứa cùng một hoạt chất **{mono['drug_name_vi']} ({mono.get('international_name_inn', '')})**. "
                        "Tuyệt đối KHÔNG uống đồng thời vì dễ gây ngộ độc/quá liều (đặc biệt độc gan với Paracetamol)."
                    ),
                })

            # Kiểm tra cảnh báo theo hồ sơ (NSAIDs + Thai kỳ / Sốt xuất huyết / Loét dạ dày / Suy thận)
            inn_low = (mono.get("international_name_inn") or mono.get("drug_name_vi") or "").lower()
            is_nsaid = any(ns in inn_low for ns in NSAID_INN_KEYWORDS)
            if is_nsaid and (is_pregnant or has_dengue or has_ulcer_or_kidney):
                reasons = []
                if has_dengue:
                    reasons.append("nghi sốt xuất huyết (nguy cơ xuất huyết nặng)")
                if is_pregnant:
                    reasons.append("đang mang thai (đặc biệt chống chỉ định 3 tháng cuối)")
                if has_ulcer_or_kidney:
                    reasons.append("tiền sử loét dạ dày hoặc suy thận")
                profile_safety_warnings.append(
                    f"⚠️ **Cảnh báo chống chỉ định theo hồ sơ:** Hoạt chất **{mono['drug_name_vi']}** thuộc nhóm NSAIDs — "
                    f"KHÔNG tự ý sử dụng khi {', '.join(reasons)}."
                )

            detected.append({
                "monograph_id": mid,
                "drug_name_vi": mono["drug_name_vi"],
                "international_name_inn": mono.get("international_name_inn", ""),
                "drug_class": mono.get("drug_class", ""),
                "prescription_status": status,
                "otc_route_scope": mono.get("otc_route_scope", "ETC_PRESCRIPTION_ONLY"),
                "otc_allowed_dosage_forms": mono.get("otc_allowed_dosage_forms", [])[:4],
                "otc_brand_examples": mono.get("otc_brand_examples", [])[:4],
                "blocked_administration_routes": mono.get("blocked_administration_routes", []),
                "matched_terms": matched_terms,
                "matched_mentions": matched_terms,
                "sections": {
                    "chi_dinh": smart_extract_clinical_section(mono.get("sections", {}).get("chi_dinh") or "", max_chars=650),
                    "chong_chi_dinh": smart_extract_clinical_section(mono.get("sections", {}).get("chong_chi_dinh") or "", max_chars=650),
                    "than_trong": smart_extract_clinical_section(mono.get("sections", {}).get("than_trong") or "", max_chars=650),
                    "lieu_luong_va_cach_dung": smart_extract_clinical_section(mono.get("sections", {}).get("lieu_luong_va_cach_dung") or "", max_chars=800),
                },
            })

        if not has_etc and self.unmonographed_non_otc_aliases:
            for alias_term in self.unmonographed_non_otc_aliases:
                if re.search(rf"\b{re.escape(alias_term)}\b", q_low):
                    has_etc = True
                    break

        return {
            "mentioned_drugs": detected,
            "has_etc_drug": has_etc,
            "has_otc_drug": has_otc,
            "has_double_dosing": len(double_dosing_warnings) > 0,
            "double_dosing_warnings": double_dosing_warnings,
            "profile_safety_warnings": profile_safety_warnings,
        }

    def match_triage_symptom_group(
        self,
        user_query: str,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ánh xạ câu hỏi + hồ sơ vào Kịch bản Hỏi bệnh Chủ động OPQRST & Điều hướng Chuyên khoa (Tầng 4)."""
        cleaned = strip_negated_red_flags_scoped(user_query).lower()
        cleaned = re.sub(
            r"\b(không|chưa|chẳng)\s+(?:hề\s+)?(?:bị\s+|có\s+|kèm\s+)?(sốt|nôn|ói|ho|khó thở|tiêu chảy|đau đầu|chóng mặt|đau ngực|đau bụng)\b",
            "",
            cleaned,
        )

        # Ưu tiên kịch bản Nhi khoa nếu hồ sơ là trẻ em < 12 tuổi hoặc câu hỏi nhắc trẻ nhỏ
        prof_age = (user_profile or {}).get("age") if (user_profile and not user_profile.get("skipped_profile")) else None
        is_pediatric_profile = isinstance(prof_age, (int, float)) and prof_age < 12
        if is_pediatric_profile or re.search(r"\b(bé|trẻ\s+em|trẻ\s+nhỏ|trẻ\s+sơ\s+sinh|\d+\s+tháng\s+tuổi)\b", cleaned):
            for sym in self.tier4_opqrst_bank:
                if sym["symptom_group_id"] == "SYM_12_PEDIATRIC_CARE":
                    return sym

        # Ưu tiên Sản phụ khoa nếu hồ sơ đang mang thai và câu hỏi có liên quan thai/đau bụng/thuốc
        prof_preg = ((user_profile or {}).get("pregnancy_status") or "").lower() if (user_profile and not user_profile.get("skipped_profile")) else ""
        if any(k in prof_preg for k in ("mang thai", "bầu")) and any(
            k in cleaned for k in ("thai", "bụng", "ra máu", "thuốc", "đau", "sốt")
        ):
            for sym in self.tier4_opqrst_bank:
                if sym["symptom_group_id"] == "SYM_11_OBGYN_WOMEN_HEALTH":
                    return sym

        scored = []
        for sym in self.tier4_opqrst_bank:
            sc = sum(1 for kw in sym.get("trigger_keywords", []) if kw in cleaned)
            if sc > 0:
                scored.append((sc, sym))
        scored.sort(key=lambda x: x[0], reverse=True)
        if scored:
            return scored[0][1]
        return self.tier4_opqrst_bank[-1] if self.tier4_opqrst_bank else {}

    @staticmethod
    def _assess_opqrst_clarification_need(
        normalized_query: str,
        drug_res: Dict[str, Any],
        triage_sym: Dict[str, Any],
    ) -> Dict[str, Any]:
        """BODHI Humble AI: đánh giá câu hỏi có đang quá mơ hồ về triệu chứng để chủ động hỏi lại 1–2 câu OPQRST không."""
        words = normalized_query.split()
        has_time_or_severity = bool(
            re.search(
                r"(\d+\s*(ngày|giờ|tuần|tháng|độ|lần|mg|ml|tuổi)|nhẹ|vừa|nặng|dữ dội|âm ỉ|kéo dài|mới bị|từ sáng|hôm qua)",
                normalized_query,
                re.I,
            )
        )
        sym_id = triage_sym.get("symptom_group_id", "SYM_14_GENERAL_MEDICATION_INQUIRY")
        is_symptom_query = sym_id != "SYM_14_GENERAL_MEDICATION_INQUIRY"
        needs = is_symptom_query and (not drug_res["mentioned_drugs"]) and (len(words) <= 10) and (not has_time_or_severity)

        suggested_qs: List[str] = []
        if needs:
            opqrst = triage_sym.get("opqrst_questions", {})
            for key in ("O_Onset", "S_Severity", "Q_Quality", "T_Timing", "R_Associated_Symptoms"):
                val = opqrst.get(key)
                if isinstance(val, str) and val.strip():
                    suggested_qs.append(val.strip())
                elif isinstance(val, list) and val:
                    suggested_qs.append(str(val[0]).strip())
                if len(suggested_qs) >= 2:
                    break

        return {
            "needs_clarification": needs,
            "suggested_opqrst_questions": suggested_qs,
        }

    def process_query(
        self,
        user_query: str,
        user_profile: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Phân tích toàn diện câu hỏi đầu vào qua Tầng 0 (Gating), Tầng 5, Tầng 1-2 và Tầng 4."""
        raw_q = (user_query or "").strip()
        normalized_query = normalize_unsigned_vietnamese(raw_q)
        is_chitchat = self.is_chitchat_or_ack(normalized_query)

        red_flag_res = self.check_red_flags(normalized_query)
        drug_res = self.detect_and_check_drugs(normalized_query, user_profile=user_profile)
        triage_sym = self.match_triage_symptom_group(normalized_query, user_profile=user_profile)

        # Nếu người bệnh hỏi về "thuốc không kê đơn / uống thuốc gì" mà chưa nêu tên thuốc cụ thể,
        # tự động tra cứu chuyên luận Dược thư Quốc gia (chỉ lấy thuốc OTC hợp lệ & an toàn với hồ sơ).
        q_low = normalized_query.lower()
        asks_for_otc = any(k in q_low for k in (
            "thuốc không kê đơn", "otc", "uống thuốc gì", "uống gì", "thuốc nào", "dùng thuốc gì", "giảm đau", "hạ sốt",
        ))
        prof_preg = ((user_profile or {}).get("pregnancy_status") or "").lower() if (user_profile and not user_profile.get("skipped_profile")) else ""
        prof_cond = ((user_profile or {}).get("underlying_conditions") or "").lower() if (user_profile and not user_profile.get("skipped_profile")) else ""
        avoid_nsaid = (
            any(k in f"{prof_preg} {q_low}" for k in ("mang thai", "bầu"))
            or any(k in f"{prof_cond} {q_low}" for k in ("loét dạ dày", "suy thận", "sốt xuất huyết"))
        )

        if not drug_res["mentioned_drugs"] and asks_for_otc and not is_chitchat:
            allowed_ids = [
                g["monograph_id"] if isinstance(g, dict) else str(g)
                for g in triage_sym.get("allowed_level4_otc_generics", [])[:3]
            ]
            mono_by_id = {m["monograph_id"]: m for m in self.tier2_monographs}
            auto_otc = []
            for mid in allowed_ids:
                mono = mono_by_id.get(mid)
                if not mono or mono.get("prescription_status") != "OTC":
                    continue
                inn_low = (mono.get("international_name_inn") or mono.get("drug_name_vi") or "").lower()
                if avoid_nsaid and any(ns in inn_low for ns in NSAID_INN_KEYWORDS):
                    continue
                auto_otc.append({
                    "monograph_id": mono["monograph_id"],
                    "drug_name_vi": mono["drug_name_vi"],
                    "international_name_inn": mono.get("international_name_inn", ""),
                    "drug_class": mono.get("drug_class", ""),
                    "prescription_status": "OTC",
                    "otc_route_scope": mono.get("otc_route_scope", "ORAL_OR_EXTERNAL_OTC"),
                    "otc_allowed_dosage_forms": mono.get("otc_allowed_dosage_forms", [])[:4],
                    "otc_brand_examples": mono.get("otc_brand_examples", [])[:4],
                    "blocked_administration_routes": mono.get("blocked_administration_routes", []),
                    "sections": {
                        "chi_dinh": (mono.get("sections", {}).get("chi_dinh") or "")[:600],
                        "chong_chi_dinh": (mono.get("sections", {}).get("chong_chi_dinh") or "")[:600],
                        "than_trong": (mono.get("sections", {}).get("than_trong") or "")[:600],
                        "lieu_luong_va_cach_dung": (mono.get("sections", {}).get("lieu_luong_va_cach_dung") or "")[:700],
                    },
                })
                if len(auto_otc) >= 2:
                    break
            if auto_otc:
                drug_res["mentioned_drugs"] = auto_otc
                drug_res["has_otc_drug"] = True

        clarification = self._assess_opqrst_clarification_need(normalized_query, drug_res, triage_sym)
        retrieval_query = build_clinical_retrieval_query(normalized_query, user_profile=user_profile)

        # Kiểm tra an toàn lâm sàng xác định: dị ứng chéo nhóm, tương tác cặp thuốc, thai kỳ, trẻ em Reye, bệnh gan/thận
        clinical_safety = evaluate_clinical_safety(
            query_text=normalized_query,
            mentioned_drugs=drug_res["mentioned_drugs"],
            user_profile=user_profile,
        )
        for w in clinical_safety.get("warnings", []):
            msg_line = f"⚠️ **{w['title']}:** {w['detail']}"
            if msg_line not in drug_res["profile_safety_warnings"]:
                drug_res["profile_safety_warnings"].append(msg_line)

        contradictions = detect_context_contradictions(
            query_text=normalized_query,
            user_profile=user_profile,
            history=history,
        )
        esi_triage = classify_esi_level(
            query_text=normalized_query,
            red_flag_res=red_flag_res,
            drug_res=drug_res,
            clinical_safety=clinical_safety,
            opqrst_clarification=clarification,
            user_profile=user_profile,
            is_chitchat=is_chitchat,
        )

        return {
            "raw_query": raw_q,
            "normalized_query": normalized_query,
            "retrieval_query": retrieval_query,
            "is_chitchat": is_chitchat,
            "red_flag_check": red_flag_res,
            "drug_check": drug_res,
            "clinical_safety": clinical_safety,
            "contradictions": contradictions,
            "esi_triage": esi_triage,
            "opqrst_clarification": clarification,
            "triage_scenario": {
                "symptom_group_id": triage_sym.get("symptom_group_id", "SYM_14_GENERAL_MEDICATION_INQUIRY"),
                "clinical_symptom_name": triage_sym.get("clinical_symptom_name", ""),
                "referral_specialties": triage_sym.get("referral_specialties", []),
                "opqrst_questions": triage_sym.get("opqrst_questions", {}),
                "risk_stratification_rules": triage_sym.get("risk_stratification_rules", {}),
                "allowed_level4_otc_generics": triage_sym.get("allowed_level4_otc_generics", []),
            },
        }
