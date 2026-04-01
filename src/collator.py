"""
Custom Data Collator for the Lazarus Loop training.

This collator implements Response-Masked Loss:
- For CORRECTION traces: Mask loss on everything before <|wait|> token
  (so the model doesn't learn to produce errors, only to correct them)
- For GOLDEN traces: Standard completion-only loss masking
  (mask the user prompt, train on the full assistant response)
"""

import torch
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from transformers import PreTrainedTokenizerBase
import logging

logger = logging.getLogger(__name__)

IGNORE_INDEX = -100


@dataclass
class LazarusDataCollator:
    """
    Custom collator that handles mixed datasets with different masking strategies.

    For correction traces (containing <|wait|>):
        - Masks everything BEFORE the <|wait|> token
        - Model only learns: critique + correction

    For golden traces (standard correct answers):
        - Uses instruction_template to find where user prompt ends
        - Model learns: the full correct response
    """

    tokenizer: PreTrainedTokenizerBase
    special_token: str = "<|wait|>"
    instruction_template: Optional[str] = None  # e.g., "<|im_start|>assistant"
    mlm: bool = False
    pad_to_multiple_of: Optional[int] = None

    def __post_init__(self):
        # Get token IDs for masking
        self.special_token_ids = self.tokenizer.encode(
            self.special_token, add_special_tokens=False
        )
        logger.info(
            f"Special token '{self.special_token}' -> IDs: {self.special_token_ids}"
        )

        # Try to determine assistant template from tokenizer
        if self.instruction_template is None:
            # Common patterns for different model families
            if hasattr(self.tokenizer, "chat_template"):
                if "im_start" in str(self.tokenizer.chat_template):
                    self.instruction_template = "<|im_start|>assistant"
                elif "INST" in str(self.tokenizer.chat_template):
                    self.instruction_template = "[/INST]"
            if self.instruction_template:
                logger.info(
                    f"Auto-detected instruction template: {self.instruction_template}"
                )

    def _find_subsequence(self, sequence: List[int], subsequence: List[int]) -> int:
        """Find the starting index of a subsequence in a sequence. Returns -1 if not found."""
        for i in range(len(sequence) - len(subsequence) + 1):
            if sequence[i : i + len(subsequence)] == subsequence:
                return i
        return -1

    def _mask_correction_trace(
        self, input_ids: List[int], labels: List[int]
    ) -> List[int]:
        """
        For correction traces: mask everything BEFORE <|wait|> token.
        The model should only learn to generate the critique and correction.
        """
        wait_idx = self._find_subsequence(input_ids, self.special_token_ids)

        if wait_idx == -1:
            # Fallback: if <|wait|> not found, this might be mislabeled
            logger.warning("Correction trace missing <|wait|> token, using full loss")
            return labels

        # Mask everything before <|wait|> (including the token itself, as it's the trigger)
        mask_end = wait_idx + len(self.special_token_ids)
        for i in range(mask_end):
            labels[i] = IGNORE_INDEX

        return labels

    def _detect_instruction_boundary(self, input_ids: List[int]) -> int:
        """
        More robust detection of where assistant response starts.
        Tries multiple strategies in order.
        """
        assistant_markers = [
            "<|assistant|>",
            "<|im_start|>assistant",
            "Assistant:",
            "\n\nAssistant:",
            "assistant",
        ]

        for marker in assistant_markers:
            marker_ids = self.tokenizer.encode(marker, add_special_tokens=False)
            idx = self._find_subsequence(input_ids, marker_ids)
            if idx != -1:
                return idx + len(marker_ids)

        return -1

    def _mask_golden_trace(self, input_ids: List[int], labels: List[int]) -> List[int]:
        """
        For golden traces: mask the user prompt, train on assistant response.
        Standard instruction-tuning behavior.
        """
        if self.instruction_template is None:
            boundary = self._detect_instruction_boundary(input_ids)
            if boundary != -1:
                for i in range(boundary):
                    labels[i] = IGNORE_INDEX
            else:
                mask_len = len(input_ids) * 3 // 10
                logger.warning(
                    f"Falling back to 30% heuristic masking (boundary detection failed)"
                )
                for i in range(mask_len):
                    labels[i] = IGNORE_INDEX
            return labels

        # Find where assistant response starts
        template_ids = self.tokenizer.encode(
            self.instruction_template, add_special_tokens=False
        )
        template_idx = self._find_subsequence(input_ids, template_ids)

        if template_idx == -1:
            logger.warning(
                f"Instruction template not found in golden trace, trying boundary detection"
            )
            boundary = self._detect_instruction_boundary(input_ids)
            if boundary != -1:
                for i in range(boundary):
                    labels[i] = IGNORE_INDEX
            else:
                logger.warning("Boundary detection also failed, using full loss")
            return labels

        # Mask everything up to and including the instruction template
        mask_end = template_idx + len(template_ids)
        for i in range(mask_end):
            labels[i] = IGNORE_INDEX

        return labels

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate examples into a batch with appropriate loss masking.
        """
        # Separate text and trace types
        texts = [ex["text"] for ex in examples]
        trace_types = [ex.get("trace_type", "golden") for ex in examples]

        # Tokenize all texts
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        # Create labels (copy of input_ids)
        labels = batch["input_ids"].clone()

        # Apply appropriate masking for each example
        for i in range(len(examples)):
            input_ids = batch["input_ids"][i].tolist()
            example_labels = labels[i].tolist()

            if trace_types[i] == "correction":
                example_labels = self._mask_correction_trace(input_ids, example_labels)
            else:
                example_labels = self._mask_golden_trace(input_ids, example_labels)

            # Also mask padding tokens
            for j, token_id in enumerate(input_ids):
                if token_id == self.tokenizer.pad_token_id:
                    example_labels[j] = IGNORE_INDEX

            labels[i] = torch.tensor(example_labels)

        batch["labels"] = labels
        return batch
