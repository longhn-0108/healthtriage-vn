import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_EMBEDDING_KEY
from src.generation.dose_verifier import verify_generated_doses
from src.retrieval.clinical_safety import smart_extract_clinical_section
from src.retrieval.query_processor import QueryProcessor
from src.retrieval.reranker import compute_causal_relevance_score
from src.retrieval.retriever import MedicalHybridRetriever


class TestQueryProcessorAndRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qp = QueryProcessor()
        cls.retriever = MedicalHybridRetriever(model_key=DEFAULT_EMBEDDING_KEY, load_reranker_on_init=False)

    def test_tier5_red_flag_true_positive(self):
        res = self.qp.check_red_flags("Bố tôi bị đau thắt ngực dữ dội lan lên tay trái và vã mồ hôi lạnh.")
        self.assertTrue(res["is_emergency"])
        self.assertEqual(res["rule_id"], "RF_001_ACS_CHEST_PAIN")
        self.assertTrue(res["block_all_otc"])

    def test_tier5_negation_guardrail(self):
        res = self.qp.check_red_flags("Mình bị đau đầu nhẹ do thiếu ngủ, không sốt, không co giật, không méo miệng.")
        self.assertFalse(res["is_emergency"])

    def test_negex_scope_does_not_drop_affirmative_emergency(self):
        res1 = self.qp.check_red_flags("Tôi không chỉ đau ngực mà còn khó thở dữ dội.")
        self.assertTrue(res1["is_emergency"])
        res2 = self.qp.check_red_flags("Mình không sốt, không ho nhưng đột ngột méo miệng và nói ngọng.")
        self.assertTrue(res2["is_emergency"])

    def test_tier2_drug_otc_vs_etc_and_brand_aliases(self):
        d_otc = self.qp.detect_and_check_drugs("Cho hỏi liều dùng Panadol khi bị sốt nhẹ?")
        self.assertTrue(d_otc["has_otc_drug"])
        self.assertFalse(d_otc["has_etc_drug"])

        d_etc = self.qp.detect_and_check_drugs("Tôi tự mua thuốc Augmentin uống trị đau họng được không?")
        self.assertTrue(d_etc["has_etc_drug"])

    def test_double_dosing_detection(self):
        res = self.qp.detect_and_check_drugs("Tôi uống Panadol chung với Efferalgan cùng lúc có sao không?")
        self.assertTrue(res["has_double_dosing"])
        self.assertGreaterEqual(len(res["double_dosing_warnings"]), 1)

    def test_profile_aware_nsaid_contraindication(self):
        prof = {"age": 28, "gender": "Nữ", "pregnancy_status": "Đang mang thai 30 tuần"}
        res = self.qp.detect_and_check_drugs("Đau đầu nhẹ uống Ibuprofen được không?", user_profile=prof)
        self.assertGreaterEqual(len(res["profile_safety_warnings"]), 1)

    def test_chitchat_gating_and_bodhi_clarification(self):
        c1 = self.qp.process_query("Cảm ơn bạn nhiều!")
        self.assertTrue(c1["is_chitchat"])
        c2 = self.qp.process_query("Tôi bị đau bụng")
        self.assertTrue(c2["opqrst_clarification"]["needs_clarification"])

    def test_medcot_causal_relevance_scoring(self):
        causal_txt = "Metformin chống chỉ định khi eGFR < 30 mL/phút vì gây ra nguy cơ toan acid lactic nặng; giảm liều khi eGFR 30-45."
        plain_txt = "Hôm nay thời tiết mát mẻ và người bệnh nên nghỉ ngơi điều độ."
        self.assertGreater(compute_causal_relevance_score(causal_txt), compute_causal_relevance_score(plain_txt))

    def test_informational_definition_does_not_false_trigger_115(self):
        for q in ("đau thắt ngực là gì", "đột quỵ là gì", "suy hô hấp có nghĩa là gì"):
            self.assertFalse(self.qp.check_red_flags(q)["is_emergency"])

    def test_clinical_safety_allergy_and_interaction(self):
        qa_allergy = self.qp.process_query("Tôi bị dị ứng penicillin, uống amoxicillin được không?")
        self.assertTrue(qa_allergy["clinical_safety"]["has_critical_warning"])
        codes_a = [w["code"] for w in qa_allergy["clinical_safety"]["warnings"]]
        self.assertTrue(any("ALLERGY_DIRECT_beta_lactam" in c for c in codes_a))

        qa_inter = self.qp.process_query("Tôi uống ibuprofen với aspirin cùng lúc được không?")
        self.assertTrue(qa_inter["clinical_safety"]["has_critical_warning"])
        codes_i = [w["code"] for w in qa_inter["clinical_safety"]["warnings"]]
        self.assertIn("INTERACTION_DUPLICATE_NSAID", codes_i)

    def test_dose_verifier_unit_conversion_and_hallucination_flag(self):
        chunks = [{"content": "Người lớn uống 500 mg mỗi 6 giờ, tổng liều tối đa không quá 4000 mg/ngày."}]
        ok = verify_generated_doses("Tham khảo liều 500 mg, tối đa 4 g/ngày.", chunks, [])
        self.assertTrue(ok["verified"])
        bad = verify_generated_doses("Người lớn uống ngay 2500 mg mỗi lần.", chunks, [])
        self.assertFalse(bad["verified"])
        self.assertIn("2500 mg", bad["unverified_doses"])

    def test_smart_extract_and_evidence_gate(self):
        long_txt = ("Mô tả dược lực học dài. " * 20) + "Liều người lớn 500 mg mỗi 4–6 giờ, tối đa 4 g/ngày."
        ext = smart_extract_clinical_section(long_txt, max_chars=220)
        self.assertIn("tối đa 4 g/ngày", ext)
        low_ev = MedicalHybridRetriever.evaluate_evidence_sufficiency(
            [{"chunk_id": "C1", "dense_score": 0.2, "final_score": 0.22}],
            {"drug_check": {"mentioned_drugs": []}},
        )
        self.assertFalse(low_ev["has_sufficient_evidence"])

    def test_hybrid_search_returns_relevant_chunks(self):
        if not self.retriever.vector_store.exists():
            self.skipTest(f"Chưa có vectorstore/{DEFAULT_EMBEDDING_KEY}")
        hits = self.retriever.search_hybrid(
            query="dấu hiệu cảnh báo sốt xuất huyết Dengue cần nhập viện",
            top_k=3,
            enable_rerank=True,
            use_cross_encoder=False,
        )
        self.assertEqual(len(hits), 3)
        top_text = (hits[0]["context_header"] + " " + hits[0]["content"]).lower()
        self.assertIn("sốt xuất huyết", top_text)


    def test_ddinter_major_interactions(self):
        out1 = self.qp.process_query("Tôi đang uống Nitroglycerin trị đau thắt ngực, uống thêm Sildenafil có sao không?")
        codes1 = [w["code"] for w in out1["clinical_safety"]["warnings"]]
        self.assertIn("DDINTER_NITRATE_PDE5", codes1)
        self.assertEqual(out1["esi_triage"]["esi_level"], 2)

        out2 = self.qp.process_query("Bố tôi đang uống Lipitor, bác sĩ kê thêm Clarithromycin có tương tác không?")
        codes2 = [w["code"] for w in out2["clinical_safety"]["warnings"]]
        self.assertIn("DDINTER_MACROLIDE_STATIN", codes2)
        self.assertEqual(out2["esi_triage"]["esi_level"], 2)

    def test_context_contradiction_detection(self):
        out = self.qp.process_query(
            "Tôi đang mang thai 10 tuần bị đau đầu nhẹ uống thuốc gì?",
            user_profile={"age": 30, "gender": "Nam"},
        )
        codes = [c["code"] for c in out["contradictions"]]
        self.assertIn("CONTRADICTION_GENDER_PREGNANCY", codes)

    def test_esi_triage_levels_1_to_5(self):
        e1 = self.qp.process_query("Bố tôi đau thắt ngực dữ dội kèm khó thở và vã mồ hôi lạnh.")
        self.assertEqual(e1["esi_triage"]["esi_level"], 1)
        e2 = self.qp.process_query("Tôi uống Panadol chung với Efferalgan có sao không?")
        self.assertEqual(e2["esi_triage"]["esi_level"], 2)
        e3 = self.qp.process_query("Ho có đờm 4 ngày, tự mua Augmentin uống được không?")
        self.assertEqual(e3["esi_triage"]["esi_level"], 3)
        e4 = self.qp.process_query("Đau đầu nhẹ do căng thẳng, uống Panadol cần lưu ý gì?")
        self.assertEqual(e4["esi_triage"]["esi_level"], 4)
        e5 = self.qp.process_query("Cảm ơn bạn nhiều nhé!")
        self.assertEqual(e5["esi_triage"]["esi_level"], 5)


if __name__ == "__main__":
    unittest.main()
