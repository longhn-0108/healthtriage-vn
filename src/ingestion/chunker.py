from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Set
import pymupdf

from src.config import (
    DOCS_PDF_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    TIER1_DAV_OTC_JSON,
    TIER2_FORMULARY_JSON,
    TIER3_CATALOG_CSV,
    TIER3_CHUNKS_JSON,
)
from src.ingestion.loader import (
    classify_document_metadata,
    is_administrative_or_toc_page,
    extract_clean_lines_from_page,
    extract_markdown_tables_from_page,
    strip_rotated_watermarks_in_memory,
)

# Danh sách từ khóa tiêu đề bài học thuần túy kỹ thuật nội viện/cận lâm sàng cần loại bỏ khỏi Giáo trình
HOSPITAL_PROCEDURE_SKIP_TOPICS = [
    "điện tâm đồ", "điện tim", "siêu âm tim", "thông tim", "chụp mạch vành",
    "chụp cắt lớp", "cộng hưởng từ", "x quang", "x-quang", "nội soi",
    "chọc dịch", "sinh thiết", "thăm dò chức năng", "đo chức năng hô hấp",
    "cơ chế đẻ", "sổ rau", "kỹ thuật mổ", "mổ lấy thai", "forceps", "giác hút",
    "khung chậu nữ về phương diện sản khoa", "xét nghiệm tế bào học", "tủy đồ",
    "huyết đồ", "đông cầm máu", "chọc hút dịch", "điện cơ", "điện não đồ"
]

SECTION_HEADING_RE = re.compile(
    r"^(?:PHẦN\s+[IVX\d]+|[IVX]{1,4}[\.\)]|\d{1,2}[\.\)]|\d{1,2}\.\d{1,2}[\.\)]?)\s+"
    r"(ĐẠI CƯƠNG|ĐỊNH NGHĨA|NGUYÊN NHÂN|CƠ CHẾ|YẾU TỐ NGUY CƠ|TRIỆU CHỨNG|LÂM SÀNG|KHÁM|"
    r"HỎI BỆNH|CẬN LÂM SÀNG|CHẨN ĐOÁN|ĐIỀU TRỊ|XỬ TRÍ|NGUYÊN TẮC|PHÒNG BỆNH|DỰ PHÒNG|"
    r"TIÊN LƯỢNG|BIẾN CHỨNG|THEO DÕI|QUẢN LÝ|CHĂM SÓC|TƯ VẤN|PHÂN LOẠI|DỊCH TỄ|BỆNH NGUYÊN)",
    re.I,
)

REFERENCE_HEADING_RE = re.compile(r"^(?:[IVX\d]+[\.\)]\s*)?TÀI LIỆU THAM KHẢO$", re.I)

RED_FLAG_KEYWORDS = [
    "cấp cứu", "nguy kịch", "đe dọa tính mạng", "tử vong", "sốc", "trụy mạch",
    "tụt huyết áp", "hôn mê", "lơ mơ", "rối loạn ý thức", "co giật", "liệt nửa người",
    "khó thở nặng", "suy hô hấp", "tím tái", "spO2 <", "đau ngực dữ dội",
    "nhồi máu cơ tim", "đột quỵ", "xuất huyết tiêu hóa", "nôn ra máu", "đi ngoài phân đen",
    "tiền sản giật", "sản giật", "thai ngoài tử cung", "vỡ tử cung", "chảy máu ồ ạt",
    "phản vệ", "ngộ độc cấp", "nhập viện ngay", "chuyển tuyến cấp cứu", "dấu hiệu nguy hiểm"
]
RED_FLAG_PATTERN = re.compile("(" + "|".join(re.escape(k) for k in RED_FLAG_KEYWORDS) + ")", re.I)

REGIMEN_LEAK_RE = re.compile(
    r"(\b\d+(?:[\.,]\d+)?\s*(?:mg/kg|mcg/kg|µg/kg|μg/kg|đơn vị/kg|ui/kg|iu/kg|mg/m2|ml/kg/giờ|mg/kg/giờ)\b|"
    r"\b(?:tiêm tĩnh mạch|truyền tĩnh mạch|tiêm bắp|tiêm dưới da|tiêm tủy sống|khí dung)\b.*?\b\d+\s*(?:mg|ml|ống|lọ|gam|g)\b|"
    r"\b(?:liều khởi đầu|liều duy trì|liều tấn công|liều bolus|phác đồ kháng sinh|kháng sinh kinh nghiệm)\b|"
    r"\b(?:đặt nội khí quản|thở máy|hóa trị|xạ trị|lọc máu liên tục|ecmo|truyền tĩnh mạch|tiêm tĩnh mạch)\b)",
    re.I,
)


def classify_clinical_section(heading_text: str, current_section: str = "dai_cuong") -> str:
    """Phân loại tiêu đề mục vào 1 trong 8 nhóm mục lâm sàng chuẩn."""
    h = heading_text.lower()
    if any(k in h for k in ["đại cương", "định nghĩa", "khái niệm", "dịch tễ", "mục tiêu", "tổng quan", "giải phẫu", "sinh lý"]):
        return "dai_cuong"
    if any(k in h for k in ["nguyên nhân", "căn nguyên", "cơ chế", "bệnh sinh", "yếu tố nguy cơ", "yếu tố thuận lợi", "nguồn truyền", "đường lây"]):
        return "nguyen_nhan"
    if any(k in h for k in ["triệu chứng", "lâm sàng", "hỏi bệnh", "khám", "biểu hiện", "bệnh sử", "tiền sử", "cơ năng", "thực thể", "tiếp cận", "nhìn", "sờ", "gõ", "nghe", "đặc điểm"]):
        return "trieu_chung_hoi_benh"
    if any(k in h for k in ["cấp cứu", "biến chứng", "nặng", "nguy hiểm", "cảnh báo", "cờ đỏ", "nhập viện", "chuyển tuyến", "sốc", "ngừng tuần hoàn", "suy hô hấp", "hôn mê", "xử trí ban đầu", "sơ cứu"]):
        return "dau_hieu_co_do_cap_cuu"
    if any(k in h for k in ["cận lâm sàng", "xét nghiệm", "chẩn đoán", "phân độ", "phân giai đoạn", "phân loại", "hình ảnh"]):
        return "chan_doan_can_lam_sang"
    if any(k in h for k in ["nguyên tắc điều trị", "điều trị không dùng thuốc", "chế độ ăn", "dinh dưỡng", "lối sống", "chăm sóc", "vật lý trị liệu", "hoạt động trị liệu", "phục hồi chức năng", "tư vấn"]):
        return "nguyen_tac_dieu_tri_cham_soc"
    if any(k in h for k in ["điều trị cụ thể", "điều trị đặc hiệu", "thuốc điều trị", "kháng sinh", "hóa trị", "xạ trị", "phẫu thuật", "ngoại khoa", "can thiệp", "lọc máu", "truyền máu", "phác đồ điều trị", "điều trị nội khoa", "điều trị", "xử trí"]):
        return "phac_do_thuoc_noi_vien_restricted"
    if any(k in h for k in ["phòng bệnh", "dự phòng", "tiên lượng", "theo dõi", "quản lý", "tái khám"]):
        return "phong_benh_theo_doi"
    return current_section


def is_new_topic_heading(line_info: Dict[str, Any], doc_type: str = "MOH_Clinical_Guideline") -> bool:
    """Nhận diện dòng tiêu đề bài bệnh hoặc chủ đề mới (IN HOA ĐẬM)."""
    txt = line_info["text"].strip()
    if len(txt) < 5 or len(txt) > 130:
        return False
    if SECTION_HEADING_RE.match(txt) or REFERENCE_HEADING_RE.match(txt):
        return False
    alpha_chars = [c for c in txt if c.isalpha()]
    if len(alpha_chars) < 4:
        return False
    upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
    if upper_ratio >= 0.88 and (line_info.get("is_bold", False) or line_info.get("size", 0) >= 11.5):
        if any(skip in txt.upper() for skip in [
            "CỘNG HÒA XÃ HỘI", "CỘNG HOÀ XÃ HỘI", "ĐỘC LẬP - TỰ DO", "BỘ Y TẾ",
            "BẢNG ", "SƠ ĐỒ ", "HÌNH ", "PHỤ LỤC", "CHÚ THÍCH", "GHI CHÚ"
        ]):
            return False
        return True
    return False


ACADEMIC_REF_CHUNK_RE = re.compile(
    r"(?:\b(?:et\s+al\.|World\s+Health\s+Organization|WHO\s*\(\d{4}\)|doi:\s*10\.|ISBN|Nhà\s+xuất\s+bản\s+Y\s+học)\b.*){2,}",
    re.I | re.S,
)


def _extract_overlap_tail(text: str, overlap_chars: int = 120) -> str:
    """Lấy phần đuôi sạch (tối đa ~overlap_chars ký tự, tại biên câu/từ) để nối overlap sang chunk kế tiếp."""
    if overlap_chars <= 0 or not text or "|" in text[-min(len(text), 200):]:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[\.\?\!])\s+", text.strip()) if s.strip()]
    if sents and 25 <= len(sents[-1]) <= overlap_chars + 40:
        return sents[-1]
    tail = text.strip()[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 20:
        tail = tail[space_idx + 1:].strip()
    return tail if len(tail) >= 25 else ""


def split_into_semantic_chunks(
    paragraphs: List[str],
    min_chars: int = 400,
    max_chars: int = 1100,
    overlap_chars: int = 120,
) -> List[str]:
    """Gom các đoạn văn (và bảng Markdown) thành chunk 400-1100 ký tự, có overlap sạch tại biên chunk."""
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def _flush_with_overlap(joiner: str = "\n"):
        nonlocal current, current_len
        if not current:
            return
        chunk_str = joiner.join(current).strip()
        if chunk_str:
            chunks.append(chunk_str)
        tail = _extract_overlap_tail(chunk_str, overlap_chars)
        if tail:
            current = [tail]
            current_len = len(tail)
        else:
            current = []
            current_len = 0

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        is_table = p.startswith("| ") and "\n| ---" in p
        if is_table:
            if current_len >= min_chars:
                chunks.append("\n".join(current).strip())
                current = []
                current_len = 0
            if len(p) <= int(max_chars * 1.5):
                if current_len + len(p) + 1 <= int(max_chars * 1.5):
                    current.append(p)
                    current_len += len(p) + 1
                else:
                    if current:
                        chunks.append("\n".join(current).strip())
                    chunks.append(p)
                    current = []
                    current_len = 0
            else:
                # Chia bảng quá dài nhưng luôn giữ lại 2 dòng header Markdown
                t_lines = p.splitlines()
                header = t_lines[:2]
                body = t_lines[2:]
                buf = list(header)
                buf_len = sum(len(x) + 1 for x in buf)
                for row_line in body:
                    if buf_len + len(row_line) + 1 > int(max_chars * 1.3) and len(buf) > 2:
                        chunks.append("\n".join(buf))
                        buf = list(header) + [row_line]
                        buf_len = sum(len(x) + 1 for x in buf)
                    else:
                        buf.append(row_line)
                        buf_len += len(row_line) + 1
                if len(buf) > 2:
                    chunks.append("\n".join(buf))
            continue

        if len(p) > max_chars:
            sentences = re.split(r"(?<=[\.\?\!;])\s+", p)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if current_len + len(sent) + 1 > max_chars and current_len >= min_chars:
                    _flush_with_overlap(" ")
                current.append(sent)
                current_len += len(sent) + 1
        else:
            if current_len + len(p) + 1 > max_chars and current_len >= min_chars:
                _flush_with_overlap("\n")
            current.append(p)
            current_len += len(p) + 1

    if current:
        rem = "\n".join(current).strip()
        if chunks and len(rem) < 180 and not rem.startswith("| "):
            # Tránh nối trùng phần overlap
            if not chunks[-1].endswith(rem):
                chunks[-1] = chunks[-1] + "\n" + rem
        elif rem:
            chunks.append(rem)
    return chunks


def process_pdf_document(
    docs_dir: str,
    meta: Dict[str, Any],
    doc_index: int,
    otc_pattern: Optional[re.Pattern] = None,
    etc_pattern: Optional[re.Pattern] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Xử lý trọn vẹn 1 tài liệu PDF thành danh sách Semantic Clinical Chunks kèm Safety Metadata."""
    filepath = os.path.join(docs_dir, meta["filename"])
    doc = pymupdf.open(filepath)
    total_pages = len(doc)

    doc_id = f"DOC_{doc_index:03d}"
    default_topic = re.sub(r"\.(pdf|docx)$", "", meta["filename"], flags=re.I).replace("_", " ").replace("-", " ")
    current_topic = default_topic
    is_symptom_textbook = "triệu chứng học" in meta["filename"].lower()
    default_sec_cat = "trieu_chung_hoi_benh" if is_symptom_textbook else "dai_cuong"
    current_section_cat = default_sec_cat
    current_section_title = "Triệu chứng & Khám lâm sàng" if is_symptom_textbook else "Nội dung chung"
    skip_current_topic = False
    in_references = False

    sections_buffer = []
    current_paragraphs = []
    sec_page_start = 1
    sec_page_end = 1
    kept_pages_count = 0
    skipped_proc_topics = set()

    def flush_section():
        nonlocal current_paragraphs
        if current_paragraphs and not skip_current_topic and not in_references:
            text_joined = " ".join(current_paragraphs).strip()
            if len(text_joined) >= 80:
                sections_buffer.append({
                    "topic_title": current_topic,
                    "section_category": current_section_cat,
                    "section_title": current_section_title,
                    "page_start": sec_page_start,
                    "page_end": sec_page_end,
                    "paragraphs": list(current_paragraphs),
                })
        current_paragraphs = []

    for p_idx in range(total_pages):
        page = doc[p_idx]
        strip_rotated_watermarks_in_memory(page)
        raw_page_text = page.get_text("text")
        if is_administrative_or_toc_page(raw_page_text, p_idx, total_pages):
            continue
        tables = extract_markdown_tables_from_page(page)
        table_bboxes = [t["bbox"] for t in tables if t.get("bbox")]
        lines = extract_clean_lines_from_page(page, exclude_bboxes=table_bboxes)
        if not lines and not tables:
            continue
        # Trộn lines và bảng theo tọa độ dọc y0 để giữ đúng mạch đọc của trang
        page_items = sorted(lines + tables, key=lambda x: x.get("y0", 0.0))
        kept_pages_count += 1
        page_num = p_idx + 1

        para_acc = []
        for l_info in page_items:
            if l_info.get("is_table"):
                if skip_current_topic or in_references:
                    continue
                if para_acc:
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []
                sec_page_end = page_num
                current_paragraphs.append(l_info["text"])
                continue
            txt = l_info["text"]
            if REFERENCE_HEADING_RE.match(txt):
                if para_acc:
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []
                flush_section()
                in_references = True
                continue

            if is_new_topic_heading(l_info, meta["doc_type"]):
                if para_acc:
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []
                flush_section()
                current_topic = txt
                current_section_cat = classify_clinical_section(txt, default_sec_cat)
                current_section_title = "Triệu chứng & Tiếp cận lâm sàng" if is_symptom_textbook else "Đại cương & Tổng quan"
                in_references = False
                sec_page_start = page_num
                sec_page_end = page_num
                if meta["doc_type"] == "Medical_University_Textbook":
                    t_low = current_topic.lower()
                    if any(pk in t_low for pk in HOSPITAL_PROCEDURE_SKIP_TOPICS):
                        skip_current_topic = True
                        skipped_proc_topics.add(current_topic)
                    else:
                        skip_current_topic = False
                else:
                    skip_current_topic = False
                continue

            if SECTION_HEADING_RE.match(txt) or (l_info["is_bold"] and len(txt) < 95 and re.match(r"^([IVX]+|\d+(\.\d+)?)[\.\)]\s+", txt)):
                if para_acc:
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []
                flush_section()
                in_references = False
                current_section_title = txt
                current_section_cat = classify_clinical_section(txt, current_section_cat)
                sec_page_start = page_num
                sec_page_end = page_num
                continue

            if skip_current_topic or in_references:
                continue

            sec_page_end = page_num
            if txt.startswith(("-", "+", "•", "▪", "♦")) or re.match(r"^[a-z\d][\.\)]\s+", txt):
                if para_acc:
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []
                para_acc.append(txt)
            else:
                para_acc.append(txt)
                if txt.endswith((".", ":", ";", "!", "?")):
                    current_paragraphs.append(" ".join(para_acc))
                    para_acc = []

        if para_acc and not skip_current_topic and not in_references:
            current_paragraphs.append(" ".join(para_acc))

    flush_section()
    doc.close()

    doc_chunks = []
    chunk_counter = 0
    unique_topics = set()
    seen_hashes = set()

    for sec in sections_buffer:
        unique_topics.add(sec["topic_title"])
        sem_chunks = split_into_semantic_chunks(sec["paragraphs"])
        for ch_text in sem_chunks:
            ch_clean = ch_text.strip()
            if len(ch_clean) < 80:
                continue
            if ACADEMIC_REF_CHUNK_RE.search(ch_clean) and len(re.findall(r"\(\d{4}\)|\b19\d{2}\b|\b20[012]\d\b", ch_clean)) >= 4:
                continue
            norm_hash = hashlib.md5(re.sub(r"\s+", " ", ch_clean.lower()).encode("utf-8")).hexdigest()
            if norm_hash in seen_hashes:
                continue
            seen_hashes.add(norm_hash)
            ch_text = ch_clean
            chunk_counter += 1
            chunk_id = f"{doc_id}_CH{chunk_counter:04d}"

            otc_matches = sorted(set(m.lower() for m in otc_pattern.findall(ch_text))) if otc_pattern else []
            etc_matches = sorted(set(m.lower() for m in etc_pattern.findall(ch_text))) if etc_pattern else []
            rf_matches = sorted(set(m.lower() for m in RED_FLAG_PATTERN.findall(ch_text)))
            has_red_flag = (sec["section_category"] == "dau_hieu_co_do_cap_cuu") or (len(rf_matches) > 0)

            is_restricted_rx = (
                sec["section_category"] == "phac_do_thuoc_noi_vien_restricted"
                or bool(REGIMEN_LEAK_RE.search(ch_text))
                or (len(etc_matches) > 0 and any(u in ch_text.lower() for u in ["mg/kg", "mg/ngày", "tiêm tĩnh mạch", "truyền tĩnh mạch", "tiêm bắp", "uống ngày", "lần/ngày"]))
            )

            context_header = f"[{meta['specialty']}] {sec['topic_title']} — {sec['section_title']}"
            doc_chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "filename": meta["filename"],
                "doc_type": meta["doc_type"],
                "authority": meta["authority"],
                "specialty": meta["specialty"],
                "publish_year": meta["publish_year"],
                "decision_number": meta["decision_number"],
                "topic_title": sec["topic_title"],
                "section_category": sec["section_category"],
                "section_title": sec["section_title"],
                "page_range": f"{sec['page_start']}-{sec['page_end']}" if sec["page_start"] != sec["page_end"] else str(sec["page_start"]),
                "context_header": context_header,
                "content": ch_text,
                "char_length": len(ch_text),
                "safety_metadata": {
                    "prescription_regimen_restricted": is_restricted_rx,
                    "has_red_flag_signals": has_red_flag,
                    "red_flag_terms": rf_matches[:8],
                    "mentioned_otc_drugs": otc_matches[:10],
                    "mentioned_etc_drugs": etc_matches[:10],
                },
            })

    summary_stat = {
        "doc_id": doc_id,
        "filename": meta["filename"],
        "specialty": meta["specialty"],
        "authority": meta["authority"],
        "publish_year": meta["publish_year"],
        "decision_number": meta["decision_number"],
        "total_pdf_pages": total_pages,
        "kept_clinical_pages": kept_pages_count,
        "topics_extracted": len(unique_topics),
        "skipped_hospital_procedure_topics": len(skipped_proc_topics),
        "total_chunks": len(doc_chunks),
    }
    return doc_chunks, summary_stat


def _build_drug_patterns() -> Tuple[Optional[re.Pattern], Optional[re.Pattern]]:
    otc_names: Set[str] = set()
    etc_names: Set[str] = set()
    if Path(TIER2_FORMULARY_JSON).exists():
        with open(TIER2_FORMULARY_JSON, "r", encoding="utf-8") as f:
            drugs = json.load(f)
        for d in drugs:
            name = (d.get("drug_name") or "").strip().lower()
            if len(name) < 4:
                continue
            status = (d.get("otc_status") or "").upper()
            if "OTC" in status and "ETC" not in status:
                otc_names.add(name)
            else:
                etc_names.add(name)
    otc_pat = (
        re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(otc_names, key=len, reverse=True)) + r")\b", re.I)
        if otc_names
        else None
    )
    etc_pat = (
        re.compile(r"\b(" + "|".join(re.escape(n) for n in sorted(etc_names, key=len, reverse=True)) + r")\b", re.I)
        if etc_names
        else None
    )
    return otc_pat, etc_pat


def clean_tier1_dav_otc() -> Dict[str, int]:
    """Lọc bỏ thuốc đã rút số đăng ký (is_da_rut_sdk=True) khỏi Tier 1 DAV OTC."""
    dav_json = Path(TIER1_DAV_OTC_JSON)
    dav_csv = RAW_DATA_DIR / "dav_otc" / "dav_otc_registry.csv"
    stats = {"before": 0, "removed_revoked": 0, "after": 0}
    if dav_json.exists():
        with open(dav_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        if isinstance(records, list):
            stats["before"] = len(records)
            kept = [r for r in records if not bool(r.get("is_da_rut_sdk", False))]
            stats["removed_revoked"] = stats["before"] - len(kept)
            stats["after"] = len(kept)
            if stats["removed_revoked"] > 0:
                with open(dav_json, "w", encoding="utf-8") as f:
                    json.dump(kept, f, ensure_ascii=False, indent=2)
    if dav_csv.exists():
        with open(dav_csv, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)
        kept_rows = [
            r for r in rows
            if str(r.get("is_da_rut_sdk", "")).strip().lower() not in ("true", "1", "yes")
        ]
        if len(kept_rows) != len(rows) and fieldnames:
            with open(dav_csv, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(kept_rows)
    return stats


def _process_one_pdf_worker(args: Tuple[int, str, str]) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    idx, fn, docs_dir = args
    otc_pat, etc_pat = _build_drug_patterns()
    meta = classify_document_metadata(fn)
    chunks, stat = process_pdf_document(
        docs_dir=docs_dir,
        meta=meta,
        doc_index=idx,
        otc_pattern=otc_pat,
        etc_pattern=etc_pat,
    )
    return idx, chunks, stat


def run_full_ingestion() -> Dict[str, Any]:
    """Chạy toàn bộ pipeline ingestion chuẩn từ đầu: lọc Tier 1 DAV + chunk toàn bộ PDF sạch sang Tier 3."""
    dav_stats = clean_tier1_dav_otc()
    pdf_files = sorted(
        f for f in os.listdir(DOCS_PDF_DIR)
        if f.lower().endswith(".pdf") and os.path.isfile(os.path.join(DOCS_PDF_DIR, f))
    )
    tasks = [(idx, fn, str(DOCS_PDF_DIR)) for idx, fn in enumerate(pdf_files, start=1)]
    results_by_idx: Dict[int, Tuple[List[Dict[str, Any]], Dict[str, Any]]] = {}
    max_workers = 2 if os.name == "nt" else min(4, max(1, (os.cpu_count() or 4) - 1))
    print(f"[Ingest] Tier 1 DAV OTC: {dav_stats}", flush=True)
    print(f"[Ingest] Đang chunk {len(pdf_files)} file PDF bằng {max_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_process_one_pdf_worker, t): t[1] for t in tasks}
        done_cnt = 0
        for fut in as_completed(futures):
            idx, chunks, stat = fut.result()
            results_by_idx[idx] = (chunks, stat)
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(pdf_files):
                print(f"  [{done_cnt}/{len(pdf_files)}] xong: {stat['filename']} ({len(chunks)} chunks)", flush=True)

    all_chunks: List[Dict[str, Any]] = []
    doc_stats: List[Dict[str, Any]] = []
    global_hashes: Set[str] = set()
    global_dups_removed = 0

    for idx in range(1, len(pdf_files) + 1):
        chunks, stat = results_by_idx[idx]
        kept_doc_chunks = []
        for ch in chunks:
            h = hashlib.md5(re.sub(r"\s+", " ", ch["content"].lower()).encode("utf-8")).hexdigest()
            if h in global_hashes:
                global_dups_removed += 1
                continue
            global_hashes.add(h)
            kept_doc_chunks.append(ch)
        stat["total_chunks"] = len(kept_doc_chunks)
        all_chunks.extend(kept_doc_chunks)
        doc_stats.append(stat)

    # Nạp thêm bộ Hướng dẫn Tự chăm sóc tại nhà (Home-Care Guides) cho các bệnh phổ biến
    home_care_path = RAW_DATA_DIR / "home_care_guides.json"
    if home_care_path.exists():
        with open(home_care_path, "r", encoding="utf-8") as hf:
            hc_docs = json.load(hf)
        for hc in hc_docs:
            hc_chunks = []
            for s_idx, sec in enumerate(hc.get("sections", []), start=1):
                ctx_hdr = f"[{hc['specialty']}] {hc['document_title_vi']} | {sec['section_title']}"
                hc_chunks.append({
                    "chunk_id": f"{hc['doc_id']}_CH{s_idx:04d}",
                    "doc_id": hc["doc_id"],
                    "filename": hc["filename"],
                    "document_title_vi": hc["document_title_vi"],
                    "specialty": hc["specialty"],
                    "topic_title": hc["topic_title"],
                    "section_category": "HOME_CARE_GUIDE",
                    "section_title": sec["section_title"],
                    "page_range": str(s_idx),
                    "context_header": ctx_hdr,
                    "content": sec["content"],
                    "safety_metadata": {
                        "prescription_regimen_restricted": False,
                        "has_red_flag_signals": "115" in sec["content"] or "cấp cứu" in sec["content"].lower(),
                        "mentioned_otc_drugs": [],
                        "mentioned_etc_drugs": [],
                    },
                })
            all_chunks.extend(hc_chunks)
            doc_stats.append({
                "doc_id": hc["doc_id"],
                "filename": hc["filename"],
                "specialty": hc["specialty"],
                "authority": "BYT / VNAGE / WHO / NHS (Curated Home-Care)",
                "publish_year": 2026,
                "decision_number": "HOME-CARE-GUIDE",
                "total_pdf_pages": len(hc_chunks),
                "kept_clinical_pages": len(hc_chunks),
                "topics_extracted": 1,
                "skipped_hospital_procedure_topics": 0,
                "total_chunks": len(hc_chunks),
            })

    with open(TIER3_CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False)

    os.makedirs(os.path.dirname(TIER3_CATALOG_CSV), exist_ok=True)
    if doc_stats:
        with open(TIER3_CATALOG_CSV, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(doc_stats[0].keys()))
            w.writeheader()
            w.writerows(doc_stats)

    ctrl_rem = sum(1 for c in all_chunks if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", c["content"]))
    kcb_rem = sum(1 for c in all_chunks if ".kcb_" in c["content"].lower() or "syt_thanhhoa_vt_" in c["content"].lower())
    low_ratio_docs = [
        {"filename": d["filename"], "chunks": d["total_chunks"], "pages": d["total_pdf_pages"]}
        for d in doc_stats
        if d["total_chunks"] < 5 or (d["total_chunks"] / max(d["total_pdf_pages"], 1)) < 0.4
    ]

    summary = {
        "dav_otc": dav_stats,
        "total_pdfs_processed": len(pdf_files),
        "total_chunks": len(all_chunks),
        "table_markdown_chunks": sum(1 for c in all_chunks if "| ---" in c["content"]),
        "restricted_inpatient_chunks": sum(1 for c in all_chunks if c["safety_metadata"]["prescription_regimen_restricted"]),
        "global_duplicates_removed": global_dups_removed,
        "remaining_control_char_chunks": ctrl_rem,
        "remaining_kcb_watermark_chunks": kcb_rem,
        "suspicious_low_chunk_pdfs": low_ratio_docs,
        "docs": doc_stats,
    }
    stats_path = PROCESSED_DATA_DIR / "tier3_build_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


if __name__ == "__main__":
    res = run_full_ingestion()
    print(json.dumps({k: v for k, v in res.items() if k != "docs"}, ensure_ascii=False, indent=2))
