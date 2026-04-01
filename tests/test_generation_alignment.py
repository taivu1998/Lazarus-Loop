import unittest

from src.generation_utils import safe_generate


class DummyOutput:
    def __init__(self, text):
        self.outputs = [type("GeneratedText", (), {"text": text})()]


class DummyLLM:
    def __init__(self, responses_per_call):
        self.responses_per_call = responses_per_call
        self.call_index = 0

    def generate(self, prompts, sampling_params):
        responses = self.responses_per_call[self.call_index]
        self.call_index += 1
        return [DummyOutput(text) for text in responses]


class GenerationAlignmentTests(unittest.TestCase):
    def test_safe_generate_preserves_source_indices_across_retries(self):
        llm = DummyLLM(
            responses_per_call=[
                ["", "draft-one", ""],
                ["draft-zero", "draft-two"],
            ]
        )

        results = safe_generate(
            llm,
            indexed_prompts=[(0, "p0"), (1, "p1"), (2, "p2")],
            sampling_params=object(),
            max_retries=2,
        )

        self.assertEqual([result.source_index for result in results], [0, 1, 2])
        self.assertEqual([result.output_text for result in results], ["draft-zero", "draft-one", "draft-two"])
        self.assertEqual([result.attempt_count for result in results], [2, 1, 2])

    def test_safe_generate_marks_missing_backend_outputs_as_empty(self):
        llm = DummyLLM(responses_per_call=[["draft-zero"]])

        results = safe_generate(
            llm,
            indexed_prompts=[(0, "p0"), (1, "p1")],
            sampling_params=object(),
            max_retries=1,
        )

        self.assertEqual(
            [(result.source_index, result.status, result.output_text) for result in results],
            [(0, "ok", "draft-zero"), (1, "empty", None)],
        )


if __name__ == "__main__":
    unittest.main()
