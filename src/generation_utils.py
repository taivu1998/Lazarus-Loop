from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


@dataclass
class ActorGenerationResult:
    source_index: int
    prompt_text: str
    output_text: Optional[str]
    status: str
    attempt_count: int
    error: Optional[str] = None


def _extract_generation_text(output: Any) -> Optional[str]:
    try:
        text = output.outputs[0].text
    except (AttributeError, IndexError, TypeError):
        return None

    if text is None:
        return None

    stripped = text.strip()
    return stripped or None


def safe_generate(
    llm,
    indexed_prompts: Sequence[Tuple[int, str]],
    sampling_params,
    max_retries: int = 3,
    logger=None,
) -> List[ActorGenerationResult]:
    """
    Generate while preserving prompt-to-output alignment even when some outputs are empty.
    Returns one result per prompt in the original order.
    """
    results = {
        source_index: ActorGenerationResult(
            source_index=source_index,
            prompt_text=prompt_text,
            output_text=None,
            status="pending",
            attempt_count=0,
        )
        for source_index, prompt_text in indexed_prompts
    }

    remaining = list(indexed_prompts)
    for attempt in range(1, max_retries + 1):
        if not remaining:
            break

        prompts = [prompt_text for _, prompt_text in remaining]
        try:
            outputs = llm.generate(prompts, sampling_params)
        except Exception as exc:
            if logger is not None:
                logger.error(
                    f"Generation failed (attempt {attempt}/{max_retries}): {exc}"
                )
            if attempt == max_retries:
                for source_index, prompt_text in remaining:
                    results[source_index] = ActorGenerationResult(
                        source_index=source_index,
                        prompt_text=prompt_text,
                        output_text=None,
                        status="failed",
                        attempt_count=attempt,
                        error=str(exc),
                    )
            continue

        next_remaining = []
        outputs = list(outputs)
        if len(outputs) != len(remaining) and logger is not None:
            logger.warning(
                "Generation backend returned "
                f"{len(outputs)} outputs for {len(remaining)} prompts on attempt {attempt}"
            )

        for position, (source_index, prompt_text) in enumerate(remaining):
            output = outputs[position] if position < len(outputs) else None
            text = _extract_generation_text(output)
            if text is not None:
                results[source_index] = ActorGenerationResult(
                    source_index=source_index,
                    prompt_text=prompt_text,
                    output_text=text,
                    status="ok",
                    attempt_count=attempt,
                )
            elif attempt == max_retries:
                results[source_index] = ActorGenerationResult(
                    source_index=source_index,
                    prompt_text=prompt_text,
                    output_text=None,
                    status="empty",
                    attempt_count=attempt,
                )
            else:
                next_remaining.append((source_index, prompt_text))

        empty_count = len(next_remaining)
        if empty_count > 0 and logger is not None:
            logger.warning(
                f"Attempt {attempt}: {empty_count} empty outputs detected; retrying those prompts"
            )
        remaining = next_remaining

    return [results[source_index] for source_index, _ in indexed_prompts]


def summarize_generation_results(results: Sequence[ActorGenerationResult]) -> dict[str, int]:
    return {
        "total_prompts": len(results),
        "successful": sum(result.status == "ok" for result in results),
        "empty": sum(result.status == "empty" for result in results),
        "failed": sum(result.status == "failed" for result in results),
        "pending": sum(result.status == "pending" for result in results),
        "retried": sum(result.attempt_count > 1 for result in results),
    }
