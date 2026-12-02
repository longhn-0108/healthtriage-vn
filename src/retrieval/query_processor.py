import os
import re
import json
from typing import Dict, List, Any, Optional

from src.config import (
    TIER2_FORMULARY_JSON,
    TIER4_OPQRST_BANK_JSON,
    TIER4_RISK_MATRIX_JSON,
    TIER5_RED_FLAG_JSON,
)

# Regex khử mệnh đề phủ định triệu chứng cờ đỏ (Negation Guardrail - tránh báo động giả 115)
NEGATION_CLEANER_REGEX = (
    r"\b(không|chưa|chẳng)\s+(hề\s+)?(bị\s+|có\s+|thấy\s+|kèm\s+|xuất hiện\s+)?"
    r"(đau\s+thắt\s+ngực|đau\s+ngực|tức\s+ngực|khó\s+thở|tím\s+tái|méo\s+miệng|yếu\s+liệt|liệt|"
    r"nói\s+ngọng|co\s+giật|hôn\s+mê|lơ\s+mơ|bất\s+tỉnh|nôn\s+ra\s+máu|ói\s+ra\s+máu|"
    r"đi\s+ngoài\s+phân\s+đen|đi\s+cầu\s+phân\s+đen|phân\s+đen|khái\s+huyết|ho\s+ra\s+máu|"
    r"sưng\s+môi|phù\s+lưỡi|ra\s+máu\s+âm\s+đạo|chảy\s+máu\s+âm\s+đạo|bỏ\s+bú|rút\s+lõm\s+lồng\s+ngực|"
    r"tụt\s+huyết\s+áp|vô\s+niệu|bí\s+tiểu|uống\s+quá\s+liều|muốn\s+tự\s+tử|ý\s+định\s+tự\s+sát)"
)


# Bộ chuẩn hóa cụm từ tiếng Việt không dấu phổ biến (giúp Retrieval & Guardrail hiểu đúng khi người dùng gõ không dấu)
UNSIGNED_VI_MAP = [
    (r"\bcam cum\b", "cảm cúm"),
    (r"\bphai lam sao\b", "phải làm sao"),
    (r"\blam sao\b", "làm sao"),
    (r"\bdau bung\b", "đau bụng"),
    (r"\bdau dau\b", "đau đầu"),
    (r"\bdau nguc\b", "đau ngực"),
    (r"\bdau that nguc\b", "đau thắt ngực"),
    (r"\bkho tho\b", "khó thở"),
    (r"\bsot cao\b", "sốt cao"),
    (r"\bsot xuat huyet\b", "sốt xuất huyết"),
    (r"\btieu chay\b", "tiêu chảy"),
    (r"\bnon ra mau\b", "nôn ra máu"),
    (r"\bphan den\b", "phân đen"),
    (r"\bco giat\b", "co giật"),
    (r"\bmeo mieng\b", "méo miệng"),
    (r"\bnoi ngong\b", "nói ngọng"),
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


def normalize_unsigned_vietnamese(text: str) -> str:
    """Chuẩn hóa nhẹ các cụm từ y tế phổ biến khi người dùng gõ không dấu mà KHÔNG thêm bất kỳ triệu chứng mới nào."""
    out = text
    for pat, repl in UNSIGNED_VI_MAP:
        out = re.sub(pat, repl, out, flags=re.I)
    return out


class QueryProcessor:
    """
    Bộ Xử lý Câu hỏi Đầu vào Đa tầng:
      1. Quét Cờ đỏ Cấp cứu 115 (Tầng 5) kèm Negation Guardrail.
      2. Nhận diện Hoạt chất / Biệt dược và kiểm tra Chốt chặn OTC vs. ETC (Tầng 1 & Tầng 2).
      3. Phân nhóm Triệu chứng vào Kịch bản Hỏi bệnh Chủ động OPQRST (Tầng 4).
    """

    def __init__(self):
        self.tier2_monographs: List[Dict[str, Any]] = self._load_json(TIER2_FORMULARY_JSON, [])
        self.tier4_opqrst_bank: List[Dict[str, Any]] = self._load_json(TIER4_OPQRST_BANK_JSON, [])
        self.tier4_risk_matrix: Dict[str, Any] = self._load_json(TIER4_RISK_MATRIX_JSON, {})
        self.tier5_red_flags: List[Dict[str, Any]] = self._load_json(TIER5_RED_FLAG_JSON, [])

        # Xây dựng chỉ mục tra cứu nhanh tên hoạt chất & biệt dược Tầng 2
        self.drug_lookup_map: Dict[str, Dict[str, Any]] = {}
        for m in self.tier2_monographs:
            name_vi = re.sub(r"\(.*?\)", "", m.get("drug_name_vi", "") or "").strip().lower()
            inn = re.sub(r"\(.*?\)", "", m.get("international_name_inn", "") or "").strip().lower()
            alias = re.sub(r"\(.*?\)", "", m.get("alias_name", "") or "").strip().lower()
            for nm in [name_vi, inn, alias]:
                if len(nm) >= 4 and not nm.startswith(("các ", "thuốc ", "dung dịch", "vắc xin", "huyết thanh")):
                    self.drug_lookup_map[nm] = m
            for brand in m.get("otc_brand_examples", [])[:10]:
                b_clean = re.split(r"[\d\(]", brand)[0].strip().lower()
                if len(b_clean) >= 5 and b_clean not in self.drug_lookup_map:
                    self.drug_lookup_map[b_clean] = m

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

    def check_red_flags(self, user_query: str) -> Dict[str, Any]:
        """Kiểm tra Tầng 5 (Red-Flag Emergency 115) sau khi đã lọc mệnh đề phủ định."""
        cleaned_text = re.sub(NEGATION_CLEANER_REGEX, " [NEGATED_SYMPTOM] ", user_query, flags=re.I)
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

    def detect_and_check_drugs(self, user_query: str) -> Dict[str, Any]:
        """Phát hiện tên thuốc trong câu hỏi và kiểm tra quy chế OTC vs. ETC (Tầng 1 & Tầng 2)."""
        if not self.drug_regex:
            return {"mentioned_drugs": [], "has_etc_drug": False, "has_otc_drug": False}

        matches = self.drug_regex.findall(user_query)
        seen_ids = set()
        detected = []
        has_etc = False
        has_otc = False

        for m_str in matches:
            mono = self.drug_lookup_map.get(m_str.lower())
            if mono and mono["monograph_id"] not in seen_ids:
                seen_ids.add(mono["monograph_id"])
                status = mono.get("prescription_status", "ETC")
                if status == "ETC":
                    has_etc = True
                else:
                    has_otc = True
                detected.append({
                    "monograph_id": mono["monograph_id"],
                    "drug_name_vi": mono["drug_name_vi"],
                    "international_name_inn": mono.get("international_name_inn", ""),
                    "drug_class": mono.get("drug_class", ""),
                    "prescription_status": status,
                    "otc_route_scope": mono.get("otc_route_scope", "ETC_PRESCRIPTION_ONLY"),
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

        return {
            "mentioned_drugs": detected,
            "has_etc_drug": has_etc,
            "has_otc_drug": has_otc,
        }

    def match_triage_symptom_group(self, user_query: str) -> Dict[str, Any]:
        """Ánh xạ câu hỏi vào Kịch bản Hỏi bệnh Chủ động OPQRST & Điều hướng Chuyên khoa (Tầng 4)."""
        cleaned = re.sub(NEGATION_CLEANER_REGEX, " ", user_query, flags=re.I)
        cleaned = re.sub(
            r"\b(không|chưa|chẳng)\s+(hề\s+)?(bị\s+|có\s+|kèm\s+)?(sốt|nôn|ói|ho|khó thở|tiêu chảy|đau đầu|chóng mặt|đau ngực|đau bụng)\b",
            "",
            cleaned.lower(),
        )

        # Ưu tiên kịch bản Nhi khoa khi đối tượng là trẻ em / bé
        if re.search(r"\b(bé|trẻ\s+em|trẻ\s+nhỏ|trẻ\s+sơ\s+sinh|\d+\s+tháng\s+tuổi)\b", cleaned):
            for sym in self.tier4_opqrst_bank:
                if sym["symptom_group_id"] == "SYM_12_PEDIATRIC_CARE":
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

    def process_query(self, user_query: str) -> Dict[str, Any]:
        """Phân tích toàn diện câu hỏi đầu vào qua Tầng 5, Tầng 1-2 và Tầng 4."""
        normalized_query = normalize_unsigned_vietnamese(user_query.strip())
        red_flag_res = self.check_red_flags(normalized_query)
        drug_res = self.detect_and_check_drugs(normalized_query)
        triage_sym = self.match_triage_symptom_group(normalized_query)

        # Nếu người bệnh hỏi về "thuốc không kê đơn / uống thuốc gì" mà chưa nêu tên thuốc cụ thể,
        # tự động tra cứu chuyên luận Dược thư Quốc gia (chỉ lấy thuốc OTC hợp lệ) của nhóm triệu chứng đó.
        q_low = normalized_query.lower()
        asks_for_otc = any(k in q_low for k in (
            "thuốc không kê đơn", "otc", "uống thuốc gì", "uống gì", "thuốc nào", "dùng thuốc gì", "giảm đau", "hạ sốt",
        ))
        if not drug_res["mentioned_drugs"] and asks_for_otc:
            allowed_ids = [
                g["monograph_id"] if isinstance(g, dict) else str(g)
                for g in triage_sym.get("allowed_level4_otc_generics", [])[:2]
            ]
            mono_by_id = {m["monograph_id"]: m for m in self.tier2_monographs}
            auto_otc = []
            for mid in allowed_ids:
                mono = mono_by_id.get(mid)
                if not mono or mono.get("prescription_status") != "OTC":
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
            if auto_otc:
                drug_res["mentioned_drugs"] = auto_otc
                drug_res["has_otc_drug"] = True

        return {
            "raw_query": user_query.strip(),
            "normalized_query": normalized_query,
            "red_flag_check": red_flag_res,
            "drug_check": drug_res,
            "triage_scenario": {
                "symptom_group_id": triage_sym.get("symptom_group_id", "SYM_14_GENERAL_MEDICATION_INQUIRY"),
                "clinical_symptom_name": triage_sym.get("clinical_symptom_name", ""),
                "referral_specialties": triage_sym.get("referral_specialties", []),
                "opqrst_questions": triage_sym.get("opqrst_questions", {}),
                "risk_stratification_rules": triage_sym.get("risk_stratification_rules", {}),
                "allowed_level4_otc_generics": triage_sym.get("allowed_level4_otc_generics", []),
            },
        }
