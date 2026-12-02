import os
import re
import json
from typing import Dict, List, Any
import pymupdf

from src.config import (
    TIER1_DAV_OTC_JSON,
    TIER2_FORMULARY_JSON,
    TIER3_CHUNKS_JSON,
    TIER4_OPQRST_BANK_JSON,
    TIER5_RED_FLAG_JSON,
)
from src.ingestion.cleaner import decode_and_normalize_span


def classify_document_metadata(filename: str) -> Dict[str, Any]:
    """Phân loại tự động Chuyên khoa, Cơ quan ban hành, Năm và Số hiệu Quyết định từ tên file PDF."""
    fn_low = filename.lower()
    if "yhn" in fn_low or "triệu chứng học" in fn_low:
        doc_type = "Medical_University_Textbook"
        authority = "Trường Đại học Y Hà Nội - Bộ môn Nội tổng hợp"
    elif "sản huế" in fn_low:
        doc_type = "Medical_University_Textbook"
        authority = "Trường Đại học Y Dược Huế - Bộ môn Phụ Sản"
    else:
        doc_type = "MOH_Clinical_Guideline"
        authority = "Bộ Y tế - Cục Quản lý Khám, chữa bệnh"

    specialty = "Nội tổng quát & Đa khoa"
    spec_rules = [
        (["suy_tim", "tha.pdf", "tăng huyết áp", "tim mạch"], "Tim mạch"),
        (["thuyen_tac_huyet_khoi"], "Tim mạch - Mạch máu"),
        (["copd", "ho_hap", "viem_phoi"], "Hô hấp"),
        (["bệnh-lao"], "Hô hấp - Truyền nhiễm (Lao)"),
        (["gan-nhiem-mo", "viem-gan"], "Tiêu hóa - Gan mật - Truyền nhiễm"),
        (["dtd-tip-2", "tien-dai-thao-duong", "nội-tiết"], "Nội tiết - Chuyển hóa"),
        (["thận-tiết-niệu"], "Thận - Tiết niệu"),
        (["cơ-xương-khớp"], "Cơ xương khớp"),
        (["dot-quy", "tuy-song", "bai-nao", "vat-ly-tri-lieu", "hoat-dong-tri-lieu", "ngon-ngu-tri-lieu"], "Thần kinh - Phục hồi chức năng"),
        (["huyết-học", "u-lympho"], "Huyết học"),
        (["ung-thu", "ut-tuyen-tien-liet"], "Ung bướu & Y học hạt nhân"),
        (["covid-19", "sot-xuat-huyet", "sởi", "sốt-rét", "sán", "giun-lươn", "não-mô-cầu", "truyền-nhiễm", "hiv-aids"], "Truyền nhiễm"),
        (["nhi-khoa", "tiêu-chảy-ở-trẻ-em"], "Nhi khoa"),
        (["sản huế", "sức-khỏe-sinh-sản"], "Sản phụ khoa"),
        (["cấp-cứu-cơ-bản", "hồi-sức-tích-cực"], "Hồi sức - Cấp cứu"),
        (["ngo-doc"], "Chống độc & Cấp cứu"),
        (["da-liễu", "viem-da-day-sung"], "Da liễu"),
        (["dị-ứng-miễn-dịch"], "Dị ứng - Miễn dịch"),
        (["tai-mũi-họng"], "Tai Mũi Họng"),
        (["bệnh-mắt"], "Nhãn khoa (Mắt)"),
        (["rhm", "răng"], "Răng Hàm Mặt"),
        (["khang-sinh", "dược-lâm-sàng"], "Dược lâm sàng & Sử dụng Kháng sinh"),
        (["cssktt"], "Tâm thần & Sức khỏe tâm thần"),
        (["triệu chứng học nội khoa tập 1"], "Đa khoa - Triệu chứng học (Cấp cứu, Hô hấp, Tim mạch, Cơ xương khớp, Thận)"),
        (["triệu chứng học nội khoa tập 2"], "Đa khoa - Triệu chứng học (Tiêu hóa, Huyết học, Nội tiết, Thần kinh, Lão khoa)"),
    ]
    for kws, spec_name in spec_rules:
        if any(k in fn_low for k in kws):
            specialty = spec_name
            break

    m_dec = re.match(r"^(\d{3,4})[_-]+(?:qd|qđ)", fn_low)
    decision = f"{m_dec.group(1)}/QĐ-BYT" if m_dec else "BYT-HD/GT"
    m_yr = re.search(r"(20[012]\d)", filename)
    year = int(m_yr.group(1)) if m_yr else 2020

    return {
        "filename": filename,
        "doc_type": doc_type,
        "authority": authority,
        "specialty": specialty,
        "publish_year": year,
        "decision_number": decision,
    }


def is_administrative_or_toc_page(page_text: str, page_idx: int, total_pages: int) -> bool:
    """Phát hiện trang Quyết định hành chính, Danh sách ban biên soạn, Lời nói đầu hoặc Mục lục."""
    t_clean = " ".join(page_text.split())
    if len(t_clean) < 60:
        return True
    t_upper = t_clean.upper()
    if page_idx <= 2 and ("BQYTE" in t_upper or "QUYETDINH" in t_upper or "CHU NGHIA VIET NAM" in t_upper):
        return True
    if page_idx <= 5 and ("QUYẾT ĐỊNH" in t_upper and ("ĐIỀU 1." in t_upper or "ĐIỀU 2." in t_upper or "NƠI NHẬN:" in t_upper)):
        if "ĐẠI CƯƠNG" not in t_upper and "ĐỊNH NGHĨA" not in t_upper and "CHẨN ĐOÁN" not in t_upper.split("QUYẾT ĐỊNH")[-1][:400]:
            return True
    if page_idx <= 12 and any(k in t_upper for k in [
        "DANH SÁCH BAN BIÊN SOẠN", "BAN BIÊN SOẠN", "HỘI ĐỒNG NGHIỆM THU",
        "THAM GIA BIÊN SOẠN", "CHỦ BIÊN:", "LỜI NÓI ĐẦU", "LỜI GIỚI THIỆU"
    ]):
        if "1. ĐẠI CƯƠNG" not in t_upper and "I. ĐẠI CƯƠNG" not in t_upper:
            return True
    dot_leaders = len(re.findall(r"\.{4,}\s*\d+", t_clean))
    if dot_leaders >= 5 or (page_idx <= 15 and "MỤC LỤC" in t_upper[:200] and dot_leaders >= 2):
        return True
    return False


def extract_clean_lines_from_page(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Trích xuất danh sách các dòng văn bản đã giải mã TCVN3/Unicode kèm thông tin in đậm & cỡ chữ."""
    d = page.get_text("dict")
    page_height = page.rect.height
    lines_out = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            bbox = line.get("bbox", [0, 0, 0, 0])
            y0, y1 = bbox[1], bbox[3]
            spans = line.get("spans", [])
            if not spans:
                continue
            decoded_parts = []
            max_size = 0.0
            is_bold = False
            for s in spans:
                txt = decode_and_normalize_span(s.get("text", ""), s.get("font", ""))
                decoded_parts.append(txt)
                sz = float(s.get("size", 0))
                if sz > max_size:
                    max_size = sz
                f_name = (s.get("font", "") or "").lower()
                flags = int(s.get("flags", 0))
                if "bold" in f_name or "vntimeh" in f_name or (flags & 16):
                    is_bold = True
            full_line = " ".join("".join(decoded_parts).split()).strip()
            if not full_line:
                continue
            if re.match(r"^(trang\s*\|?\s*)?\d{1,4}$", full_line, re.I):
                continue
            if (y0 < 48 or y1 > page_height - 45) and len(full_line) < 95:
                if re.match(r"^(\d+\s+)?(hướng dẫn chẩn đoán|chương\s+\d+|bộ y tế|tài liệu đào tạo)", full_line, re.I):
                    continue
            lines_out.append({
                "text": full_line,
                "size": round(max_size, 1),
                "is_bold": is_bold,
                "y0": round(y0, 1),
            })
    return lines_out


def load_all_processed_tiers() -> Dict[str, Any]:
    """Đọc nhanh toàn bộ 5 Tầng dữ liệu JSON đã chuẩn hóa."""
    data = {}
    for key, path in [
        ("tier1_dav_otc", TIER1_DAV_OTC_JSON),
        ("tier2_formulary", TIER2_FORMULARY_JSON),
        ("tier3_chunks", TIER3_CHUNKS_JSON),
        ("tier4_opqrst", TIER4_OPQRST_BANK_JSON),
        ("tier5_redflags", TIER5_RED_FLAG_JSON),
    ]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data[key] = json.load(f)
        else:
            data[key] = []
    return data
