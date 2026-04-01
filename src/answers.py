import re
from dataclasses import dataclass
from typing import Optional

NUMBER_PATTERN = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
BOXED_PATTERN = re.compile(r"\\boxed\{([^{}]+)\}")
EXPLICIT_ANSWER_PATTERN = re.compile(
    r"(?:the answer is|final answer(?: is)?|answer(?: is)?|answer:|=)\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedAnswer:
    value: Optional[str]
    strategy: Optional[str]


@dataclass(frozen=True)
class AnswerComparison:
    predicted_answer: Optional[str]
    ground_truth_answer: Optional[str]
    is_correct: bool
    status: str


def _normalize_answer_value(value: str) -> str:
    return value.replace(",", "").strip()


def _extract_last_number(text: str) -> Optional[str]:
    matches = NUMBER_PATTERN.findall(text)
    if not matches:
        return None
    return _normalize_answer_value(matches[-1])


def _extract_from_segment(segment: str, strategy: str) -> ExtractedAnswer:
    explicit = EXPLICIT_ANSWER_PATTERN.findall(segment)
    if explicit:
        return ExtractedAnswer(_normalize_answer_value(explicit[-1]), strategy)

    number = _extract_last_number(segment)
    if number is not None:
        return ExtractedAnswer(number, strategy)

    cleaned = segment.strip()
    return ExtractedAnswer(cleaned or None, strategy if cleaned else None)


def extract_final_answer(text: str) -> ExtractedAnswer:
    """
    Extract the final numerical answer from model or dataset text.

    Preference order:
    1. GSM8K '####' marker
    2. Boxed math answer
    3. Explicit 'answer is X' phrasing
    4. Last number in the text
    """
    if not text:
        return ExtractedAnswer(None, None)

    if "####" in text:
        tail = text.split("####")[-1]
        extracted = _extract_from_segment(tail, "gsm8k_hash")
        if extracted.value is not None:
            return extracted

    boxed_matches = BOXED_PATTERN.findall(text)
    if boxed_matches:
        extracted = _extract_from_segment(boxed_matches[-1], "boxed")
        if extracted.value is not None:
            return extracted

    explicit_matches = EXPLICIT_ANSWER_PATTERN.findall(text)
    if explicit_matches:
        return ExtractedAnswer(
            _normalize_answer_value(explicit_matches[-1]), "explicit_phrase"
        )

    last_number = _extract_last_number(text)
    if last_number is not None:
        return ExtractedAnswer(last_number, "last_number")

    return ExtractedAnswer(None, None)


def compare_answer_values(
    predicted: Optional[str], ground_truth: Optional[str], tolerance: float = 0.01
) -> bool:
    """Compare extracted answers with exact and numeric matching."""
    if predicted is None or ground_truth is None:
        return False

    normalized_predicted = _normalize_answer_value(predicted)
    normalized_ground_truth = _normalize_answer_value(ground_truth)

    if normalized_predicted == normalized_ground_truth:
        return True

    try:
        return abs(float(normalized_predicted) - float(normalized_ground_truth)) < tolerance
    except ValueError:
        return False


def evaluate_answer_text(prediction_text: str, ground_truth_text: str) -> AnswerComparison:
    """Parse both texts and report whether the predicted final answer is correct."""
    predicted = extract_final_answer(prediction_text)
    ground_truth = extract_final_answer(ground_truth_text)

    if ground_truth.value is None:
        return AnswerComparison(
            predicted_answer=predicted.value,
            ground_truth_answer=None,
            is_correct=False,
            status="unparseable_ground_truth",
        )

    if predicted.value is None:
        return AnswerComparison(
            predicted_answer=None,
            ground_truth_answer=ground_truth.value,
            is_correct=False,
            status="unparseable_prediction",
        )

    is_correct = compare_answer_values(predicted.value, ground_truth.value)
    return AnswerComparison(
        predicted_answer=predicted.value,
        ground_truth_answer=ground_truth.value,
        is_correct=is_correct,
        status="correct" if is_correct else "incorrect",
    )


def extract_answer(text: str) -> Optional[str]:
    """Compatibility wrapper for existing call sites."""
    return extract_final_answer(text).value


def check_answer(predicted: Optional[str], ground_truth: str) -> bool:
    """Compatibility wrapper for existing call sites using a pre-extracted prediction."""
    return compare_answer_values(predicted, extract_final_answer(ground_truth).value)
