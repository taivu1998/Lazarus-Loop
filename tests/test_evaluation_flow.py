import unittest

import torch

from scripts.evaluate import generate_refined_response, generate_response


class DummyBatch(dict):
    def to(self, device):
        return DummyBatch({key: value.to(device) for key, value in self.items()})


class DummyTokenizer:
    pad_token_id = 0

    def __init__(self):
        self.decode_map = {
            101: "Prompt includes answer 4",
            102: "Assistant:",
            103: "<|wait|>",
            201: "I am unsure",
            202: "The answer is 4",
            203: "</s>",
        }

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, return_tensors=None
    ):
        if return_tensors == "pt":
            return torch.tensor([[101, 102]])

        if tokenize is False:
            return "Prompt includes answer 4\nAssistant:"

        return torch.tensor([[101, 102]])

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        return DummyBatch({"input_ids": torch.tensor([[101, 102, 103]])})

    def decode(self, token_ids, skip_special_tokens=False):
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        pieces = []
        for token_id in token_ids:
            piece = self.decode_map[token_id]
            if skip_special_tokens and piece in {"<|wait|>", "</s>"}:
                continue
            pieces.append(piece)
        return " ".join(pieces).strip()


class DummyModel:
    def __init__(self):
        self.call_count = 0

    def generate(self, inputs=None, **kwargs):
        self.call_count += 1

        if inputs is None:
            inputs = kwargs["input_ids"]

        if self.call_count == 1:
            new_tokens = torch.tensor([[201, 203]])
        else:
            new_tokens = torch.tensor([[202, 203]])

        return torch.cat([inputs, new_tokens], dim=1)


class EvaluationFlowTests(unittest.TestCase):
    def test_generate_response_scores_only_new_tokens(self):
        model = DummyModel()
        tokenizer = DummyTokenizer()

        record = generate_response(model, tokenizer, "What is 2+2?", device="cpu")

        self.assertEqual(record.continuation_text, "I am unsure")
        self.assertIsNone(record.parsed_answer)

    def test_generate_refined_response_returns_only_refinement_continuation(self):
        model = DummyModel()
        tokenizer = DummyTokenizer()

        _ = generate_response(model, tokenizer, "What is 2+2?", device="cpu")
        refined = generate_refined_response(
            model,
            tokenizer,
            "What is 2+2?",
            "Draft says 5",
            special_token="<|wait|>",
            device="cpu",
        )

        self.assertEqual(refined.continuation_text, "The answer is 4")
        self.assertEqual(refined.parsed_answer, "4")
        self.assertNotIn("Prompt includes answer 4", refined.continuation_text)


if __name__ == "__main__":
    unittest.main()
