import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import storage
from app.main import app
from src.pipeline import verify_numeric_grounding


class TestAppAndPipeline(unittest.TestCase):
    def test_verify_numeric_grounding(self):
        chunks = [{"content": "Paracetamol liều người lớn 500 mg mỗi 6 giờ, tối đa 4 g/ngày."}]
        qa = {"drug_check": {"mentioned_drugs": []}}

        ok = verify_numeric_grounding("Có thể uống 500 mg mỗi 6 giờ.", chunks, qa)
        self.assertEqual(ok["ungrounded_numbers"], [])
        self.assertEqual(ok["numeric_grounded_ratio"], 1.0)

        bad = verify_numeric_grounding("Uống ngay 1500 mg mỗi 2 giờ.", chunks, qa)
        self.assertIn("1500 mg", bad["ungrounded_numbers"])
        self.assertLess(bad["numeric_grounded_ratio"], 1.0)

    def test_storage_profile_and_chat_log_roundtrip(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            tmp_db = Path(tmpdir) / "test_state.db"
            with patch.object(storage, "DB_PATH", tmp_db):
                storage.init_db()
                prof = storage.upsert_user_profile(
                    user_id="u_test_1",
                    full_name="Nguyen Van A",
                    age=32,
                    gender="Nam",
                    underlying_conditions="Viêm dạ dày",
                )
                self.assertEqual(prof["user_id"], "u_test_1")
                loaded = storage.get_user("u_test_1")
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["age"], 32)

                log_id = storage.log_chat_turn(
                    user_id="u_test_1",
                    query="Đau đầu nhẹ uống gì?",
                    answer="Theo dõi và nghỉ ngơi.",
                    route="NORMAL_RAG",
                    latency_ms=12.5,
                )
                self.assertTrue(storage.update_chat_feedback(log_id, "up"))
                logs = storage.list_chat_logs(user_id="u_test_1")
                self.assertEqual(len(logs), 1)
                self.assertEqual(logs[0]["feedback"], "up")

    def test_admin_auth_and_session_boot(self):
        client = TestClient(app, raise_server_exceptions=False)
        boot = client.get("/api/session/boot")
        self.assertEqual(boot.status_code, 200)
        self.assertIn("boot_id", boot.json())

        bad_auth = client.post("/api/admin/auth", json={"passcode": "wrong_pass"})
        self.assertEqual(bad_auth.status_code, 401)

    def test_pipeline_wires_esi_triage_and_evidence_gate(self):
        from src.pipeline import HealthTriageRAGPipeline
        from src.retrieval.query_processor import QueryProcessor
        from src.generation.prompt import PromptBuilder

        pipe = HealthTriageRAGPipeline.__new__(HealthTriageRAGPipeline)
        pipe.query_processor = QueryProcessor()
        pipe.prompt_builder = PromptBuilder()
        pipe.use_cross_encoder_reranker = False

        class _FakeRetriever:
            @staticmethod
            def search_hybrid(**kwargs):
                return [{"chunk_id": "c1", "content": "Theo dõi nghỉ ngơi.", "final_score": 0.1, "dense_score": 0.1}]

            @staticmethod
            def evaluate_evidence_sufficiency(chunks, query_analysis=None):
                from src.retrieval.retriever import MedicalHybridRetriever
                return MedicalHybridRetriever.evaluate_evidence_sufficiency(chunks, query_analysis=query_analysis)

        class _FakeGenerator:
            @staticmethod
            def generate(**kwargs):
                return {"answer": "Nên nghỉ ngơi.", "backend_used": "mock"}

        pipe.retriever = _FakeRetriever()
        pipe.generator = _FakeGenerator()

        res = pipe.answer("Tôi bị đau đầu nhẹ do căng thẳng")
        self.assertEqual(res["esi_triage"]["esi_level"], 4)
        self.assertEqual(res["triage_level"], "LEVEL_4_INFO_AND_TRIAGE")
        self.assertFalse(res["evidence_sufficiency"]["has_sufficient_evidence"])
        self.assertEqual(res["evidence_sufficiency"]["kept_chunks"], 0)
        self.assertIn("Lưu ý bằng chứng", res["answer"])


if __name__ == "__main__":
    unittest.main()
