"""Offline checks for exact impact filtering from numbered source records."""
import unittest

from orchestration import _answer_risk_impact_filter


class StructuredRiskFilterTests(unittest.TestCase):
    def test_returns_only_records_with_exact_requested_impact(self):
        evidence = [{
            "id": "page-1",
            "text": (
                "Acme Project Plan\nRisk register\n"
                "1. API integration may take longer\nLikelihood: Medium\nImpact: High\n"
                "1. Data quality affects reporting\nLikelihood: Medium\nImpact: Medium\n"
                "1. Team capacity affects schedule\nLikelihood: Medium\nImpact: Medium"
            ),
        }]
        answer = _answer_risk_impact_filter("Which risks have medium impact?", evidence)
        self.assertIn("Data quality affects reporting", answer)
        self.assertIn("Team capacity affects schedule", answer)
        self.assertNotIn("API integration", answer)

    def test_unrelated_question_falls_back_to_normal_synthesis(self):
        self.assertIsNone(_answer_risk_impact_filter("What is the project status?", []))


if __name__ == "__main__":
    unittest.main()
