from datasets import Dataset
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)


class LazarusDatasetBuilder:
    """
    Constructs the training dataset by mixing 'Golden Traces' (Standard)
    and 'Correction Traces' (Lazarus Loop).
    """

    def __init__(self, tokenizer, special_token: str = "<|wait|>"):
        self.tokenizer = tokenizer
        self.special_token = special_token

    def format_correction_trace(self, entry: Dict[str, str]) -> str:
        """
        Format: User -> Wrong Draft -> <|wait|> -> Critique -> Correction

        The DataCollator will mask the loss up to the <|wait|> token,
        so the model only learns the correction policy, not the error.
        """
        question = entry["question"]
        wrong_draft = entry["wrong_draft"]
        critique = entry["critique"]
        correction = entry["correction"]

        # We wrap the entire sequence (Draft + Wait + Critique + Fix) as one Assistant turn.
        full_response = f"{wrong_draft} {self.special_token} **Critique:** {critique}\n\n**Correction:** {correction}"

        return self.tokenizer.apply_chat_template(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": full_response},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def format_golden_trace(self, entry: Dict[str, str]) -> str:
        """Format: User -> Correct Answer (Standard SFT)"""
        return self.tokenizer.apply_chat_template(
            [
                {"role": "user", "content": entry["question"]},
                {"role": "assistant", "content": entry["answer"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def prepare_dataset(self, mixed_data: List[Dict[str, Any]]) -> Dataset:
        """
        Prepares the dataset with both text and trace_type columns.
        trace_type is used by the custom collator to apply different masking strategies.
        """
        formatted_texts = []
        trace_types = []

        for item in mixed_data:
            if item["type"] == "correction":
                formatted_texts.append(self.format_correction_trace(item))
                trace_types.append("correction")
            else:
                formatted_texts.append(self.format_golden_trace(item))
                trace_types.append("golden")

        logger.info(
            f"Prepared {len(formatted_texts)} examples: "
            f"{trace_types.count('correction')} correction, "
            f"{trace_types.count('golden')} golden"
        )

        return Dataset.from_dict({"text": formatted_texts, "trace_type": trace_types})
