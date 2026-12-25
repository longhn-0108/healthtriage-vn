"""
Tự động tải các Hướng dẫn Chẩn đoán & Điều trị mới nhất của Bộ Y tế (2024–2026)
về thư mục `DOCS_PDF_DIR`, tự động kiểm định:
  1. Magic bytes PDF thật (%PDF-)
  2. Digital-Text Quality Gate (tỷ lệ trang có văn bản >= 85%, tách riêng file scan ảnh)
  3. Xuất nhật ký nguồn chuẩn quản trị `data/raw/source_registry.csv`
"""

import csv
import datetime
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin

import pymupdf
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DOCS_PDF_DIR, RAW_DATA_DIR

OUT_DIR = DOCS_PDF_DIR
SCAN_DIR = OUT_DIR / "_scanned_needs_review"
REGISTRY_CSV = RAW_DATA_DIR / "source_registry.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "application/pdf,text/html,*/*;q=0.8",
}

TCVN_RE = re.compile(r"(bÖnh|chÈn|®o¸n|®iÒu|trÞ|h−íng|ng−êi|thuèc)")

# Danh sách mục tiêu ưu tiên cao (PDF trực tiếp + các quyết định cần tìm từ kcb.vn)
DIRECT_TARGETS: List[Dict[str, str]] = [
    {
        "filename": "HD_Di_ung_Mien_dich_lam_sang_2026.pdf",
        "decision_number": "HD-2026-11-17/BYT",
        "issue_date": "2026-11-17",
        "specialty": "Dị ứng - Miễn dịch",
        "replaces_file": "HD_Chan_doan_dieu_tri_Di_ung_Mien_dich_2014.pdf",
        "url": "https://dongthap.gov.vn/documents/1589390/11890711/Q%C4%90.%20HD%20Mi%E1%BB%85n%20d%E1%BB%8Bch%20d%E1%BB%8B%20%E1%BB%A9ng%20l%C3%A2m%20s%C3%A0ng.2026.11.17.signed_1795515480156.pdf/f4c76c51-afe3-3724-69bd-68673c4874eb",
    },
    {
        "filename": "2147_QD-BYT_Viem_phoi_cong_dong_nguoi_lon_2026.pdf",
        "decision_number": "2147/QĐ-BYT",
        "issue_date": "2026-07-15",
        "specialty": "Hô hấp",
        "replaces_file": "HD_Chan_doan_dieu_tri_Benh_Ho_hap_2012.pdf",
        "url": "https://dongthap.gov.vn/documents/1589390/9809196/H%C6%B0%E1%BB%9Bng%20d%E1%BA%ABn%20C%C4%90.signed_1784251001643.pdf/d0bb5497-9bbd-ddf2-0102-1dc62ac5fa58",
    },
    {
        "filename": "1505_QD-BYT_Ebola_2026.pdf",
        "decision_number": "1505/QĐ-BYT",
        "issue_date": "2026-05-25",
        "specialty": "Truyền nhiễm",
        "replaces_file": "Hướng-dẫn-chẩn-đoán-và-điều-trị-Ebola.pdf",
        "url": "https://dongthap.gov.vn/documents/1589390/11890711/1505_QD-BYT_1794875499018.pdf/8a1fc3a2-197e-d81b-6d87-51ef095fde4f",
    },
    {
        "filename": "HD_Suy_dinh_duong_cap_tinh_tre_em_0_59_thang_2026.pdf",
        "decision_number": "HD-2026-09-24/BYT",
        "issue_date": "2026-09-24",
        "specialty": "Nhi khoa",
        "replaces_file": "",
        "url": "https://kcb.vn/upload/2005611/20260924/Q__ban_hanh_TL.signed_6bdd3.pdf",
    },
    {
        "filename": "292_QD-BYT_Tay_chan_mieng_2024.pdf",
        "decision_number": "292/QĐ-BYT",
        "issue_date": "2024-02-06",
        "specialty": "Nhi khoa",
        "replaces_file": "",
        "url": "https://benhvienhatrung.vn/wp-content/uploads/2024/02/quyet-dinh-chan-doan-dieu-tri-benh-tay-chan-mieng.pdf",
    },
    {
        "filename": "2058_QD-BYT_Roi_loan_tam_than_2020.pdf",
        "decision_number": "2058/QĐ-BYT",
        "issue_date": "2020-05-14",
        "specialty": "Tâm thần & Sức khỏe tâm thần",
        "replaces_file": "",
        "url": "https://benhvienquynhon.gov.vn/wp-content/uploads/2023/05/copy-of-21-2058_qd-byt-huong-dan-chan-doan-va-dieu-tr-rltt.pdf",
    },
]

# Các văn bản cần tự động quét tìm link PDF trực tiếp từ cổng kcb.vn/phac-do
KCB_AUTO_DISCOVER_RULES = [
    {
        "filename": "3848_QD-BYT_Sot_xuat_huyet_Dengue_2026.pdf",
        "decision_number": "3848/QĐ-BYT",
        "issue_date": "2026-12-08",
        "specialty": "Truyền nhiễm",
        "replaces_file": "",
        "match_keywords": ["3848", "sốt xuất huyết", "sot-xuat-huyet", "dengue"],
    },
    {
        "filename": "1740_QD-BYT_Viem_gan_virus_B_2026.pdf",
        "decision_number": "1740/QĐ-BYT",
        "issue_date": "2026-06-16",
        "specialty": "Tiêu hóa - Gan mật - Truyền nhiễm",
        "replaces_file": "Hướng-dẫn-chẩn-đoán-và-điều-trị-bệnh-viêm-gan-vi-rút-B.pdf",
        "match_keywords": ["1740", "viêm gan vi rút b", "viem-gan-vi-rut-b", "viem gan b"],
    },
    {
        "filename": "162_QD-BYT_Benh_Lao_2024.pdf",
        "decision_number": "162/QĐ-BYT",
        "issue_date": "2024-01-19",
        "specialty": "Hô hấp - Truyền nhiễm (Lao)",
        "replaces_file": "Huong-dan-chan-doan-dieu-tri-du-phong-benh-lao-ban-hành-kèm-Q-.pdf",
        "match_keywords": ["162/qđ-byt", "162_qd", "bệnh lao", "benh-lao"],
    },
    {
        "filename": "5481_QD-BYT_Dai_thao_duong_tip_2_2020.pdf",
        "decision_number": "5481/QĐ-BYT",
        "issue_date": "2020-12-30",
        "specialty": "Nội tiết - Chuyển hóa",
        "replaces_file": "3319_QD-BYT_HD-chan-doan-dieu-tri-DTD-tip-2-2017.pdf",
        "match_keywords": ["5481", "đái tháo đường típ 2", "dai-thao-duong"],
    },
    {
        "filename": "1840_QD-BYT_Cum_mua_2025.pdf",
        "decision_number": "1840/QĐ-BYT",
        "issue_date": "2025-06-03",
        "specialty": "Truyền nhiễm",
        "replaces_file": "",
        "match_keywords": ["1840", "cúm mùa", "cum mua", "cum-mua"],
    },
    {
        "filename": "1019_QD-BYT_Benh_Soi_2025.pdf",
        "decision_number": "1019/QĐ-BYT",
        "issue_date": "2025-03-26",
        "specialty": "Truyền nhiễm",
        "replaces_file": "",
        "match_keywords": ["1019", "bệnh sởi", "benh soi", "benh-soi"],
    },
]


def discover_kcb_pdf_links() -> List[Dict[str, str]]:
    """Quét nhanh trang kcb.vn/phac-do để tìm link PDF của các QĐ 3848, 1740, 162, 5481."""
    found: List[Dict[str, str]] = []
    pages_to_scan = [
        "https://kcb.vn/phac-do",
        "https://kcb.vn/thu-vien-tai-lieu",
        "https://daithaoduong.kcb.vn/",
    ]
    all_article_links = []
    all_direct_pdfs = []

    for base_url in pages_to_scan:
        try:
            r = requests.get(base_url, headers=HEADERS, timeout=20, verify=False)
            if r.status_code != 200:
                continue
            html = r.text
            for m in re.finditer(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', html, re.I | re.S):
                href = urljoin(base_url, m.group(1).strip())
                text = re.sub(r"<[^>]+>", " ", m.group(2)).strip()
                text_low = " ".join(text.split()).lower()
                if ".pdf" in href.lower():
                    all_direct_pdfs.append((href, text_low))
                elif "kcb.vn" in href.lower():
                    all_article_links.append((href, text_low))
        except Exception as e:
            print(f"  [Discover warn] {base_url}: {e}")

    for rule in KCB_AUTO_DISCOVER_RULES:
        kws = rule["match_keywords"]
        pdf_url: Optional[str] = None
        # 1. Tìm trực tiếp trong link PDF
        for href, txt in all_direct_pdfs:
            blob = f"{href.lower()} {txt}"
            if any(k in blob for k in kws):
                pdf_url = href
                break
        # 2. Nếu là trang bài viết trên kcb.vn, mở bài viết tìm link .pdf bên trong
        if not pdf_url:
            for href, txt in all_article_links:
                blob = f"{href.lower()} {txt}"
                if any(k in blob for k in kws):
                    try:
                        ar = requests.get(href, headers=HEADERS, timeout=20, verify=False)
                        if ar.status_code == 200:
                            pm = re.search(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', ar.text, re.I)
                            if pm:
                                pdf_url = urljoin(href, pm.group(1).strip())
                                break
                    except Exception:
                        pass
        if pdf_url:
            item = dict(rule)
            item["url"] = pdf_url
            found.append(item)
            print(f"  [Discovered] {rule['decision_number']} -> {pdf_url}")
        else:
            print(f"  [Not found auto] {rule['decision_number']} ({rule['filename']})")
    return found


def inspect_pdf_quality(pdf_path: Path) -> Dict[str, object]:
    """Chạy Digital-Text Quality Gate bằng PyMuPDF."""
    doc = pymupdf.open(str(pdf_path))
    total = len(doc)
    empty = 0
    tcvn_pages = 0
    for i in range(total):
        txt = doc[i].get_text("text").strip()
        if len(txt) < 50:
            empty += 1
        if TCVN_RE.search(txt):
            tcvn_pages += 1
    doc.close()
    ratio = round((total - empty) / max(1, total), 4)
    return {
        "total_pages": total,
        "empty_pages": empty,
        "digital_text_ratio": ratio,
        "tcvn3_pages": tcvn_pages,
        "digital_text_ok": (total > 0 and ratio >= 0.85),
    }


def download_and_validate() -> None:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCAN_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. QUÉT TÌM LINK PDF CHÍNH THỐNG TRÊN KCB.VN ===")
    discovered = discover_kcb_pdf_links()
    targets = DIRECT_TARGETS + discovered

    print(f"\n=== 2. TẢI & KIỂM ĐỊNH QUALITY GATE ({len(targets)} TÀI LIỆU) ===")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []

    for item in targets:
        fn = item["filename"]
        url = item["url"]
        print(f"-> Đang tải [{item['decision_number']}] {fn} ...")
        rec = {
            "filename": fn,
            "decision_number": item["decision_number"],
            "issue_date": item["issue_date"],
            "specialty": item["specialty"],
            "replaces_file": item.get("replaces_file", ""),
            "source_url": url,
            "crawled_at": now_str,
            "status": "FAILED",
            "total_pages": 0,
            "digital_text_ratio": 0.0,
            "size_kb": 0.0,
            "saved_path": "",
            "note": "",
        }
        try:
            resp = requests.get(url, headers=HEADERS, timeout=45, verify=False, allow_redirects=True)
            content = resp.content
            if resp.status_code != 200:
                rec["note"] = f"HTTP {resp.status_code}"
                print(f"   [FAIL] HTTP {resp.status_code}")
                rows.append(rec)
                continue
            if not content.startswith(b"%PDF-"):
                rec["note"] = f"Not a valid PDF (Content-Type={resp.headers.get('Content-Type','')})"
                print(f"   [FAIL] Không phải file PDF thật ({rec['note']})")
                rows.append(rec)
                continue

            tmp_path = OUT_DIR / fn
            tmp_path.write_bytes(content)
            rec["size_kb"] = round(len(content) / 1024.0, 1)

            q = inspect_pdf_quality(tmp_path)
            rec["total_pages"] = q["total_pages"]
            rec["digital_text_ratio"] = q["digital_text_ratio"]

            if q["digital_text_ok"]:
                rec["status"] = "PASSED_DIGITAL_TEXT"
                rec["saved_path"] = str(tmp_path.relative_to(PROJECT_ROOT))
                print(f"   [PASS] Digital Text OK ({q['total_pages']} trang, {q['digital_text_ratio']*100:.1f}% text, {rec['size_kb']} KB)")
            else:
                scan_path = SCAN_DIR / fn
                tmp_path.replace(scan_path)
                rec["status"] = "SCANNED_NEEDS_REVIEW"
                rec["saved_path"] = str(scan_path.relative_to(PROJECT_ROOT))
                rec["note"] = f"PDF scan ảnh ({q['empty_pages']}/{q['total_pages']} trang không có text)"
                print(f"   [WARN - SCAN] Đã tách sang _scanned_needs_review/ ({q['digital_text_ratio']*100:.1f}% text)")
        except Exception as e:
            rec["note"] = str(e)[:180]
            print(f"   [ERROR] {rec['note']}")
        rows.append(rec)

    fieldnames = [
        "filename", "decision_number", "issue_date", "specialty", "replaces_file",
        "source_url", "crawled_at", "status", "total_pages", "digital_text_ratio",
        "size_kb", "saved_path", "note",
    ]
    with open(REGISTRY_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    passed = sum(1 for r in rows if r["status"] == "PASSED_DIGITAL_TEXT")
    scanned = sum(1 for r in rows if r["status"] == "SCANNED_NEEDS_REVIEW")
    failed = sum(1 for r in rows if r["status"] == "FAILED")
    print(f"\n=== HOÀN TẤT: PASS Digital={passed} | Scan (tách riêng)={scanned} | Fail={failed} ===")
    print(f"Nhật ký nguồn lưu tại: {REGISTRY_CSV}")


if __name__ == "__main__":
    download_and_validate()
