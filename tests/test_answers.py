import unittest

from scripts.generate_traces import check_answer_correct
from src.answers import extract_answer, evaluate_answer_text


class AnswerParsingTests(unittest.TestCase):
    def test_extract_answer_prefers_final_marker(self):
        text = "Work here\n#### 128"
        self.assertEqual(extract_answer(text), "128")

    def test_substring_false_positive_is_rejected(self):
        self.assertFalse(
            check_answer_correct(
                "I first guessed 42, but the final answer is 142.",
                "#### 42",
            )
        )

    def test_evaluate_answer_reports_unparseable_prediction(self):
        comparison = evaluate_answer_text("I cannot tell.", "#### 9")
        self.assertEqual(comparison.status, "unparseable_prediction")
        self.assertFalse(comparison.is_correct)


if __name__ == "__main__":
    unittest.main()
