"""Five offline edge cases for the RAG recovery and routing logic.

Run with: python -m unittest -v test_recovery.py
"""
import unittest

from recovery import choose_next_step, recover_answer


class RecoveryEdgeCaseTests(unittest.TestCase):
    def test_empty_retrieval_reports_no_information(self):
        answer = recover_answer("What changed?", [], reason="No passages were retrieved.")
        self.assertIn("couldn't find relevant information", answer)
        self.assertIn("No passages were retrieved", answer)

    def test_irrelevant_hits_at_limit_recover_without_citing_them(self):
        state = {"round": 3, "relevant": False, "sufficient": False}
        self.assertEqual(choose_next_step(state, max_rounds=3), "recover")
        answer = recover_answer(
            "What are the project risks?",
            [{"id": "unrelated-1", "text": "Lunch menu for Friday", "metadata": {"url": "https://example.test/menu"}}],
            reason="Retrieved passages were unrelated.",
        )
        self.assertIn("won't infer an answer", answer)
        self.assertNotIn("example.test", answer)

    def test_transient_retriever_error_routes_to_recovery(self):
        state = {"round": 1, "relevant": False, "recovery_reason": "Retriever unavailable (TimeoutError)."}
        self.assertEqual(choose_next_step(state, max_rounds=3), "recover")
        answer = recover_answer("Find the decision", [], reason=state["recovery_reason"])
        self.assertIn("TimeoutError", answer)

    def test_relevant_but_incomplete_evidence_gets_one_more_search(self):
        state = {"round": 1, "relevant": True, "sufficient": False}
        self.assertEqual(choose_next_step(state, max_rounds=3), "plan")

    def test_relevant_partial_evidence_at_limit_can_be_synthesized_cautiously(self):
        state = {"round": 3, "relevant": True, "sufficient": False}
        self.assertEqual(choose_next_step(state, max_rounds=3), "synthesize")


if __name__ == "__main__":
    unittest.main()
