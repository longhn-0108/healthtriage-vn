import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ingestion.cleaner import decode_and_normalize_span, sanitize_medical_pua_text, fix_otilde_bug
from src.ingestion.chunker import classify_clinical_section, split_into_semantic_chunks


class TestCleanerAndChunker(unittest.TestCase):
    def test_tcvn3_and_pua_decoding(self):
        # Kiểm tra giải mã TCVN3 (.VnTime / .VnTimeH)
        tcvn_sample = "§iÒu trÞ bÖnh h−íng dÉn"
        decoded = decode_and_normalize_span(tcvn_sample, font_name=".VnTime")
        self.assertIn("Điều trị bệnh hướng dẫn", decoded)

        # Kiểm tra giải mã ký tự Toán học / Y khoa Symbol (PUA)
        pua_sample = "trẻ em \uf0b3 10 tuổi, liều \uf0a3 100 mg, Cường \uf0622"
        clean_pua = sanitize_medical_pua_text(pua_sample)
        self.assertIn("≥", clean_pua)
        self.assertIn("≤", clean_pua)
        self.assertIn("β2", clean_pua)

    def test_otilde_font_fix(self):
        self.assertEqual(fix_otilde_bug("DỰ PHÕNG VÀ THĂM DÕ"), "DỰ PHÒNG VÀ THĂM DÒ")

    def test_section_classification(self):
        self.assertEqual(classify_clinical_section("I. ĐẠI CƯƠNG"), "dai_cuong")
        self.assertEqual(classify_clinical_section("2. Triệu chứng lâm sàng"), "trieu_chung_hoi_benh")
        self.assertEqual(classify_clinical_section("IV. Phác đồ điều trị kháng sinh"), "phac_do_thuoc_noi_vien_restricted")

    def test_semantic_chunk_splitting(self):
        paras = [
            "Đoạn văn thứ nhất mô tả triệu chứng lâm sàng của bệnh nhân sốt xuất huyết Dengue ngày thứ 3 với các biểu hiện sốt cao đột ngột liên tục.",
            "Đoạn văn thứ hai mô tả các dấu hiệu cảnh báo cần nhập viện ngay lập tức bao gồm đau bụng vùng gan, nôn nhiều, lừ đừ, chảy máu niêm mạc.",
            "Đoạn văn thứ ba hướng dẫn bù dịch sớm bằng đường uống với dung dịch Oresol pha đúng tỷ lệ quy định của Bộ Y tế."
        ]
        chunks = split_into_semantic_chunks(paras, min_chars=120, max_chars=260)
        self.assertTrue(len(chunks) >= 2)
        for ch in chunks:
            self.assertTrue(len(ch) >= 80)


if __name__ == "__main__":
    unittest.main()
