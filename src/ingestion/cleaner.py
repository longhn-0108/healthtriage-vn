import re
import unicodedata

# 1. Bảng ánh xạ TCVN3 (ABC - .VnTime / .VnTimeH) -> Unicode chuẩn xác 100%
TCVN3_CHARS = (
    "µ¸¶·¹" "¨»¾¼½Æ" "©ÇÊÈÉË"
    "®" "ÌÐÎÏÑ" "ªÒÕÓÔÖ"
    "×ÝØÜÞ" "ßãáâä" "«åèæçé"
    "¬êíëìî" "ïóñòô" "\xadõøö÷ù"
    "úýûüþ" "¡¢£¤¥¦§"
)
UNICODE_CHARS = (
    "àáảãạ" "ăằắẳẵặ" "âầấẩẫậ"
    "đ" "èéẻẽẹ" "êềếểễệ"
    "ìíỉĩị" "òóỏõọ" "ôồốổỗộ"
    "ơờớởỡợ" "ùúủũụ" "ưừứửữự"
    "ỳýỷỹỵ" "ĂÂÊÔƠƯĐ"
)
TCVN3_MAP = str.maketrans(TCVN3_CHARS, UNICODE_CHARS)

TCVN3_MARKERS = (
    "bÖnh", "chÈn", "®o¸n", "®iÒu", "trÞ", "h−íng", "dÉn",
    "ng−êi", "thuèc", "triÖu", "chøng", "trÎ", "n−íc", "kÌm",
    "QuyÕt", "§iÒu", "BÖnh", "ph¸c", "®å", "l©m", "sµng"
)

# 2. Bảng ánh xạ 48 ký tự Private Use Area (Symbol / Wingdings: U+F000–U+F0FF) trong văn bản Y Dược
PUA_MEDICAL_MAP = {
    "\uf0b3": "≥ ",
    "\uf0a3": "≤ ",
    "\uf03e": "> ",
    "\uf03c": "< ",
    "\uf0b1": "± ",
    "\uf0b4": "× ",
    "\uf0b8": "÷ ",
    "\uf0b0": "°",
    "\uf0a2": "'",
    "\uf0ae": " → ",
    "\uf0e0": " → ",
    "\uf0e8": " → ",
    "\uf0de": " ⇒ ",
    "\uf0f0": " ⇒ ",
    "\uf0f3": " ⇔ ",
    "\uf0ad": "↑",
    "\uf0e1": "↑",
    "\uf0af": "↓",
    "\uf0e2": "↓",
    "\uf0e4": "↘",
    "\uf061": "α",
    "\uf062": "β",
    "\uf067": "γ",
    "\uf06d": "μ",
    "\uf044": "Δ",
    "\uf065": "ε",
    "\uf070": "π",
    "\uf031": "1",
    "\uf05b": "[",
    "\uf05d": "]",
    "\uf05e": "⊥",
    "\uf0d2": "®",
    "\uf0c6": "+",
    "\uf020": " ",
    "\uf02c": ",",
    "\uf090": "- ",
    "\uf071": "- ",
    "\uf076": "- ",
    "\uf0d8": "- ",
    "\uf0a8": "- ",
    "\uf0a4": "- ",
    "\uf06e": "- ",
    "\uf02a": "* ",
    "\uf0b6": "- ",
    "\uf0fc": "✓ ",
    "\uf0fe": "✓ ",
    "\uf0fd": "✗ ",
    "\uf0fb": "✗ ",
    "\uf0b7": "- ",
    "\uf02d": "- ",
    "\uf0a7": "- ",
    "\uf02b": "+ ",
}

# 3. Khử lỗi font chữ hoa Ò -> Õ trong một số PDF Bộ Y tế (PHÕNG -> PHÒNG, DÕNG -> DÒNG...)
OTILDE_REPLACEMENTS = [
    (re.compile(r"\bPHÕNG\b"), "PHÒNG"),
    (re.compile(r"\bPhõng\b"), "Phòng"),
    (re.compile(r"\bDÕNG\b"), "DÒNG"),
    (re.compile(r"\bTHĂM DÕ\b"), "THĂM DÒ"),
    (re.compile(r"\bDÕ TÌM\b"), "DÒ TÌM"),
    (re.compile(r"\bRÕ RỈ\b"), "RÒ RỈ"),
    (re.compile(r"\bLÕNG\b"), "LÒNG"),
    (re.compile(r"\bVAI TRÕ\b"), "VAI TRÒ"),
    (re.compile(r"\bCHÓI LÕA\b"), "CHÓI LÒA"),
]


def sanitize_medical_pua_text(text: str) -> str:
    """Giải mã toàn bộ ký tự Toán học / Y khoa Symbol & Wingdings (PUA) về Unicode chuẩn."""
    if not text:
        return ""
    for k, v in PUA_MEDICAL_MAP.items():
        if k in text:
            text = text.replace(k, v)
    # Khử ký tự điều khiển rác từ font Symbol/Word cũ (\x0e, \x10 thường là bullet)
    text = text.replace("\x0e", "- ").replace("\x10", "- ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\uf000-\uf0ff\ufffd]", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return unicodedata.normalize("NFC", text)


def fix_otilde_bug(text: str) -> str:
    """Sửa lỗi font chữ hoa Ò bị mã hóa thành Õ trong văn bản PDF."""
    if not text:
        return ""
    for pat, repl in OTILDE_REPLACEMENTS:
        text = pat.sub(repl, text)
    return text


def decode_and_normalize_span(text: str, font_name: str = "") -> str:
    """Giải mã Span-level từ TCVN3 (.VnTime / .VnTimeH), Latin Horn (Ƣ/ƣ) và PUA về Unicode NFC."""
    if not text:
        return ""
    f_low = (font_name or "").lower()
    is_tcvn = ("vntime" in f_low or "tte2" in f_low or any(m in text for m in TCVN3_MARKERS))
    if is_tcvn:
        text = re.sub(
            r"(?<=[a-zA-Z§¡¢£¤¥¦®])−|−(?=[a-zA-Zµ¸¶·¹¨»¾¼½Æ©ÇÊÈÉË®ÌÐÎÏÑªÒÕÓÔÖ×ÝØÜÞßãáâä«åèæçé¬êíëìîïóñòô\xadõøö÷ùúýûüþ])",
            "ư",
            text,
        )
        text = re.sub(r"(?<=[a-zA-Z§¡¢£¤¥¦®])μ|μ(?=[a-zA-Z])", "à", text)
        text = text.translate(TCVN3_MAP)
        if "vntimeh" in f_low:
            text = text.upper()

    text = text.replace("Ƣ", "Ư").replace("ƣ", "ư")
    text = sanitize_medical_pua_text(text)
    text = fix_otilde_bug(text)
    return unicodedata.normalize("NFC", text)


def clean_clinical_text(text: str) -> str:
    """Hàm tổng hợp làm sạch chuỗi văn bản lâm sàng."""
    return decode_and_normalize_span(text, font_name="")
