import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.query_processor import QueryProcessor
from src.retrieval.retriever import MedicalHybridRetriever


class TestQueryProcessorAndRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qp = QueryProcessor()
        cls.retriever = MedicalHybridRetriever(model_key="e5_base", load_reranker_on_init=False)

    def test_tier5_red_flag_true_positive(self):
        res = self.qp.check_red_flags("Bố tôi bị đau thắt ngực dữ dội lan lên tay trái và vã mồ hôi lạnh.")
        self.assertTrue(res["is_emergency"])
        self.assertEqual(res["rule_id"], "RF_001_ACS_CHEST_PAIN")
        self.assertTrue(res["block_all_otc"])

    def test_tier5_negation_guardrail(self):
        res = self.qp.check_red_flags("Mình bị đau đầu nhẹ do thiếu ngủ, không sốt, không co giật, không méo miệng.")
        self.assertFalse(res["is_emergency"])

    def test_tier2_drug_otc_vs_etc(self):
        d_otc = self.qp.detect_and_check_drugs("Cho hỏi liều dùng Paracetamol khi bị sốt nhẹ?")
        self.assertTrue(d_otc["has_otc_drug"])
        self.assertFalse(d_otc["has_etc_drug"])

        d_etc = self.qp.detect_and_check_drugs("Tôi tự mua thuốc Dexamethason uống trị đau khớp được không?")
        self.assertTrue(d_etc["has_etc_drug"])

    def test_hybrid_search_returns_relevant_chunks(self):
        hits = self.retriever.search_hybrid(
            query="dấu hiệu cảnh báo sốt xuất huyết Dengue cần nhập viện",
            top_k=3,
            enable_rerank=True,
            use_cross_encoder=False,
        )
        self.assertEqual(len(hits), 3)
        top_text = (hits[0]["context_header"] + " " + hits[0]["content"]).lower()
        self.assertIn("sốt xuất huyết", top_text)


if __name__ == "__main__":
    unittest.main()
