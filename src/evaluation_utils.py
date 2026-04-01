from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import torch

END_MARKERS = ("<|im_end|>", "<|eot_id|>", "</s>", "<|endoftext|>")


@dataclass
class GenerationRecord:
    prompt_text: str
    continuation_text: str
    parsed_answer: Optional[str]
    metadata: dict[str, Any] = field(default_factory=dict)


def _get_input_ids(model_inputs: Any) -> torch.Tensor:
    if isinstance(model_inputs, Mapping):
        return model_inputs["input_ids"]
    return model_inputs


def decode_new_tokens(
    tokenizer,
    model_inputs: Any,
    output_ids: torch.Tensor,
    skip_special_tokens: bool = False,
) -> str:
    """Decode only the newly generated tokens, excluding the prompt/input tokens."""
    input_ids = _get_input_ids(model_inputs)
    input_length = int(input_ids.shape[-1])
    generated_ids = output_ids[0, input_length:]
    if generated_ids.numel() == 0:
        return ""
    return tokenizer.decode(generated_ids, skip_special_tokens=skip_special_tokens)


def strip_terminal_markers(text: str) -> str:
    cleaned = text.strip()
    for marker in END_MARKERS:
        cleaned = cleaned.replace(marker, "")
    return cleaned.strip()


def prepare_draft_for_refinement(draft_continuation: str) -> str:
    """Normalize the draft continuation before injecting the wait token."""
    return strip_terminal_markers(draft_continuation)


def extract_refined_body(continuation_text: str, special_token: str) -> str:
    """
    Extract the post-wait refinement body from continuation-only text.

    When decoding only new tokens, the continuation is usually already post-wait.
    This helper still handles the token if a backend emits it again.
    """
    refined = continuation_text
    if special_token and special_token in refined:
        refined = refined.split(special_token, 1)[1]
    return strip_terminal_markers(refined)
