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
from src.ingestion.cleaner import decode_and_normalize_span, sanitize_medical_pua_text, fix_otilde_bug

WATERMARK_SIG_RE = re.compile(
    r"(?:\.kcb_|syt_[a-z0-9_]+_vt_|[a-z0-9._]+\.kcb_[A-Za-z ]+_\d{2}/\d{2}/20\d{2})",
    re.I,
)


def strip_rotated_watermarks_in_memory(page: pymupdf.Page) -> int:
    """Xóa chữ ký số / watermark xoay dọc (Cục KCB, Sở Y tế) trên trang in-memory TRƯỚC KHI tách bảng & text."""
    removed = 0
    try:
        d = page.get_text("dict")
        redacts = []
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                dx, dy = line.get("dir", (1.0, 0.0))
                txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                is_rotated = abs(dx - 1.0) > 0.15 or abs(dy) > 0.15
                is_sig_stamp = bool(WATERMARK_SIG_RE.search(txt))
                if (is_rotated and len(txt) >= 2) or is_sig_stamp:
                    bbox = line.get("bbox")
                    if bbox:
                        redacts.append(pymupdf.Rect(bbox))
        if redacts:
            for r in redacts:
                page.add_redact_annot(r, fill=None)
            # Chỉ xóa text watermark, giữ nguyên nét vẽ đường kẻ bảng (graphics=0) và ảnh (images=0)
            page.apply_redactions(images=0, graphics=0)
            removed = len(redacts)
    except Exception:
        return 0
    return removed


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
        (["copd", "ho_hap", "viem_phoi", "hen-phế-quản"], "Hô hấp"),
        (["bệnh-lao", "benh_lao"], "Hô hấp - Truyền nhiễm (Lao)"),
        (["gan-nhiem-mo", "viem-gan", "viem_gan", "viêm-gan"], "Tiêu hóa - Gan mật - Truyền nhiễm"),
        (["dtd-tip-2", "dai-thao-duong", "tien-dai-thao-duong", "nội-tiết"], "Nội tiết - Chuyển hóa"),
        (["thận-tiết-niệu", "benh_than", "benh-than"], "Thận - Tiết niệu"),
        (["cơ-xương-khớp"], "Cơ xương khớp"),
        (["dot-quy", "tuy-song", "bai-nao", "vat-ly-tri-lieu", "hoat-dong-tri-lieu", "ngon-ngu-tri-lieu", "chan-thuong-so-nao", "nao-ung-thuy"], "Thần kinh - Phục hồi chức năng"),
        (["huyết-học", "u-lympho"], "Huyết học"),
        (["ung-thu", "ut-tuyen-tien-liet", "yhhn"], "Ung bướu & Y học hạt nhân"),
        (["covid-19", "sot-xuat-huyet", "sot_xuat_huyet", "dengue", "ebola", "mers-cov", "sởi", "sốt-rét", "sán", "giun-lươn", "não-mô-cầu", "truyen-nhiem", "truyền-nhiễm", "hiv-aids"], "Truyền nhiễm"),
        (["nhi-khoa", "tre_em", "trẻ-em", "tay_chan_mieng", "suy_dinh_duong"], "Nhi khoa"),
        (["sản huế", "sản-phụ-khoa", "sức-khỏe-sinh-sản"], "Sản phụ khoa"),
        (["cấp-cứu-cơ-bản", "hồi-sức-tích-cực"], "Hồi sức - Cấp cứu"),
        (["ngo-doc", "rắn-lục"], "Chống độc & Cấp cứu"),
        (["da-lieu", "da-liễu", "viem-da-day-sung"], "Da liễu"),
        (["di_ung", "dị-ứng-miễn-dịch"], "Dị ứng - Miễn dịch"),
        (["tmh", "tai-mũi-họng"], "Tai Mũi Họng"),
        (["benh_mat", "bệnh-mắt"], "Nhãn khoa (Mắt)"),
        (["rhm", "răng"], "Răng Hàm Mặt"),
        (["khang-sinh", "kháng-sinh", "dược-lâm-sàng"], "Dược lâm sàng & Sử dụng Kháng sinh"),
        (["cssktt"], "Tâm thần & Sức khỏe tâm thần"),
        (["triệu chứng học nội khoa tập 1"], "Đa khoa - Triệu chứng học (Cấp cứu, Hô hấp, Tim mạch, Cơ xương khớp, Thận)"),
        (["triệu chứng học nội khoa tập 2"], "Đa khoa - Triệu chứng học (Tiêu hóa, Huyết học, Nội tiết, Thần kinh, Lão khoa)"),
    ]
    for kws, spec_name in spec_rules:
        if any(k in fn_low for k in kws):
            specialty = spec_name
            break

    m_dec = re.match(r"^(\d{3,4})[_-]+(?:qd|qđ)", fn_low)
    if not m_dec:
        m_dec = re.search(r"quyet[-_]?dinh[-_]?(\d{3,4})[-_]?qd", fn_low)
    if m_dec:
        decision = f"{m_dec.group(1)}/QĐ-BYT"
    elif "benh_than_man_va_mot_so_benh_ly_than__2024" in fn_low:
        decision = "2388/QĐ-BYT"
    elif "1857_huong_dan_suy_tim" in fn_low:
        decision = "1857/QĐ-BYT"
    elif "qd-1762" in fn_low:
        decision = "1762/QĐ-BYT"
    else:
        decision = "BYT-HD/GT"
    m_yr = re.search(r"(20[012]\d)", filename)
    if m_yr:
        year = int(m_yr.group(1))
    elif "viem_gan_vi_rut_b_-_final_2" in fn_low:
        year = 2025
    elif "5481" in fn_low:
        year = 2020
    else:
        year = 2020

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


def extract_markdown_tables_from_page(page: pymupdf.Page) -> List[Dict[str, Any]]:
    """Trích xuất các bảng y khoa (ngưỡng chẩn đoán, phân độ, liều lượng) sang Markdown chuẩn kèm bbox."""
    tables_out: List[Dict[str, Any]] = []
    try:
        # Fast-path: trang không có đường kẻ vector (drawings) sẽ không có bảng kẻ ô -> bỏ qua find_tables()
        drawings = page.get_drawings()
        if not drawings or len(drawings) < 4 or len(drawings) > 2500:
            return tables_out
        finder = page.find_tables()
        tabs = getattr(finder, "tables", None) or []
    except Exception:
        return tables_out

    for tb in tabs:
        try:
            raw_rows = tb.extract() or []
            bbox = tuple(tb.bbox) if getattr(tb, "bbox", None) else None
        except Exception:
            continue
        if not raw_rows or len(raw_rows) < 2:
            continue
        cleaned_rows: List[List[str]] = []
        max_cols = 0
        for row in raw_rows:
            if not row:
                continue
            cells = []
            for cell in row:
                c_txt = "" if cell is None else " ".join(str(cell).replace("|", "/").split())
                c_txt = fix_otilde_bug(sanitize_medical_pua_text(c_txt))
                cells.append(c_txt)
            if any(cells):
                cleaned_rows.append(cells)
                max_cols = max(max_cols, len(cells))
        if max_cols < 2 or len(cleaned_rows) < 2:
            continue
        # Bỏ qua bảng layout rác toàn ô trống
        non_empty_cells = sum(1 for r in cleaned_rows for c in r if c)
        if non_empty_cells < 4:
            continue
        # Chuẩn hóa số cột & dựng Markdown
        md_lines = []
        for idx, r in enumerate(cleaned_rows):
            padded = r + [""] * (max_cols - len(r))
            md_lines.append("| " + " | ".join(padded) + " |")
            if idx == 0:
                md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        md_text = "\n".join(md_lines)
        if len(md_text) < 40:
            continue
        tables_out.append({
            "text": md_text,
            "bbox": bbox,
            "y0": round(bbox[1], 1) if bbox else 0.0,
            "is_table": True,
            "is_bold": False,
            "size": 10.0,
        })
    return tables_out


def _bbox_overlaps(line_bbox: List[float], table_bboxes: List[tuple]) -> bool:
    if not table_bboxes:
        return False
    lx0, ly0, lx1, ly1 = line_bbox
    cx = (lx0 + lx1) * 0.5
    cy = (ly0 + ly1) * 0.5
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - 2 <= cx <= tx1 + 2) and (ty0 - 2 <= cy <= ty1 + 2):
            return True
    return False


def extract_clean_lines_from_page(
    page: pymupdf.Page,
    exclude_bboxes: List[tuple] = None,
) -> List[Dict[str, Any]]:
    """Trích xuất danh sách các dòng văn bản đã giải mã TCVN3/Unicode kèm thông tin in đậm & cỡ chữ."""
    d = page.get_text("dict")
    page_height = page.rect.height
    lines_out = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            dx, dy = line.get("dir", (1.0, 0.0))
            if abs(dx - 1.0) > 0.15 or abs(dy) > 0.15:
                continue
            bbox = line.get("bbox", [0, 0, 0, 0])
            if exclude_bboxes and _bbox_overlaps(bbox, exclude_bboxes):
                continue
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
