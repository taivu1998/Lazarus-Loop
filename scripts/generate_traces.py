"""
Day 1: The "Failure & Fix" Factory.

This script implements the Actor-Critic data synthesis pipeline:
1. Actor (vLLM): Generates drafts with high temperature to induce errors
2. Filter: Identifies failures by checking against ground truth
3. Teacher (GPT-4o-mini): Critiques failures and provides corrections

Output: Mixed dataset of correction traces and golden traces for SFT.
"""

from __future__ import annotations

import sys
import os
import json
from typing import Optional, Dict, Any, List

from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.append(os.getcwd())
from src.answers import evaluate_answer_text, extract_answer
from src.generation_utils import safe_generate, summarize_generation_results
from src.utils import setup_logger, seed_everything
from src.config_parser import parse_args_and_merge

logger = setup_logger("TraceGen")


def validate_vllm_model(llm, test_prompt: str = "Hello") -> bool:
    """
    Validate vLLM model can generate before starting main loop.
    """
    try:
        from vllm import SamplingParams

        test_params = SamplingParams(temperature=0.0, max_tokens=10)
        outputs = llm.generate([test_prompt], test_params)
        if outputs and outputs[0].outputs[0].text is not None:
            logger.info("vLLM model validation successful")
            return True
    except Exception as e:
        logger.error(f"vLLM validation failed: {e}")
        return False


def get_teacher_critique(
    client,
    question: str,
    wrong_draft: str,
    ground_truth: str,
    teacher_model: str = "gpt-4o-mini",
) -> Optional[Dict[str, str]]:
    """
    Calls the Teacher model (GPT-4o-mini) to act as the Oracle Critic.
    Returns critique and correction in JSON format.
    """
    prompt = f"""You are a math tutor reviewing a student's work.

Problem: {question}

Student's Incorrect Attempt:
{wrong_draft}

The correct final answer is: {ground_truth.split("####")[-1].strip()}

Your task:
1. Identify the specific logic error or calculation mistake in the student's attempt.
2. Write a brief, constructive critique (1-2 sentences) explaining what went wrong.
3. Provide the complete, correct step-by-step solution.

Respond in JSON format:
{{
    "critique": "Brief explanation of what went wrong",
    "correction": "Complete step-by-step correct solution ending with the final answer"
}}"""

    try:
        completion = client.chat.completions.create(
            model=teacher_model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.3,  # Low temp for consistent critiques
        )
        result = json.loads(completion.choices[0].message.content)

        # Validate response has required fields
        if "critique" in result and "correction" in result:
            return result
        else:
            logger.warning(f"Teacher response missing required fields: {result}")
            return None

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse Teacher JSON response: {e}")
        return None
    except Exception as e:
        logger.error(f"Teacher API Failed: {e}")
        return None


def extract_answer_number(text: str) -> Optional[str]:
    """
    Extract the final numerical answer from GSM8K format.
    GSM8K uses #### to mark the final answer.
    """
    return extract_answer(text)


def check_answer_correct(actor_output: str, ground_truth: str) -> bool:
    """
    Check if the actor's output contains the correct answer.
    Uses shared final-answer parsing to avoid substring false positives.
    """
    return evaluate_answer_text(actor_output, ground_truth).is_correct


def format_prompt_for_model(tokenizer, question: str) -> str:
    """
    Use the tokenizer's chat template to format prompts consistently.
    This ensures compatibility across different model families.
    """
    messages = [{"role": "user", "content": question}]

    # Use the model's native chat template
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        # Fallback for models without chat template
        prompt = f"Question: {question}\n\nAnswer: "

    return prompt


def main():
    config = parse_args_and_merge()
    seed_everything(config["project"]["seed"])

    # Configuration
    num_samples = config["data"].get("num_failures_to_generate", 2000)
    mix_ratio = config["data"].get("mix_ratio", 0.5)
    teacher_model = config["data"].get("teacher_model", "gpt-4o-mini")

    logger.info(f"Configuration:")
    logger.info(f"  - Target samples: {num_samples}")
    logger.info(f"  - Mix ratio (failures): {mix_ratio}")
    logger.info(f"  - Teacher model: {teacher_model}")

    # 1. Load GSM8K
    logger.info("Loading GSM8K Train split...")
    dataset = load_dataset(
        config["data"]["dataset_name"], config["data"]["subset"], split="train"
    )
    logger.info(f"Loaded {len(dataset)} training examples")

    # 2. Load tokenizer for proper chat formatting
    logger.info("Loading tokenizer for chat template...")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["base_model"], trust_remote_code=True
    )

    # 3. Actor Generation (vLLM)
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "vLLM is required for trace generation. Install it before running 'make data'."
        ) from exc

    logger.info(f"Initializing vLLM Actor with {config['model']['base_model']}...")
    llm = LLM(
        model=config["model"]["base_model"],
        trust_remote_code=True,
        dtype="auto",  # Let vLLM choose optimal dtype
        gpu_memory_utilization=0.85,
    )

    # Validate vLLM model before starting generation
    logger.info("Validating vLLM model...")
    if not validate_vllm_model(llm):
        raise RuntimeError(
            "vLLM model validation failed! Cannot proceed with generation."
        )

    # High temperature for diverse outputs (induces more errors)
    sampling_params = SamplingParams(
        temperature=1.0,
        max_tokens=512,
        top_p=0.95,
    )

    # Process in batches for efficiency
    # We need more samples than target to account for filtering
    sample_size = min(len(dataset), num_samples * 2)
    selected_indices = list(range(sample_size))

    logger.info(f"Preparing {sample_size} prompts...")
    indexed_prompts = [
        (dataset_index, format_prompt_for_model(tokenizer, dataset[dataset_index]["question"]))
        for dataset_index in selected_indices
    ]

    logger.info("Generating Actor drafts (this may take a while)...")
    generation_results = safe_generate(
        llm,
        indexed_prompts,
        sampling_params,
        max_retries=3,
        logger=logger,
    )

    generation_summary = summarize_generation_results(generation_results)
    if generation_summary["successful"] == 0:
        logger.error("No valid outputs generated! Exiting.")
        return

    # 4. Filter & Critique
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError(
            "The OpenAI Python SDK is required for teacher critiques."
        ) from exc

    client = OpenAI(api_key=api_key)

    correction_traces: List[Dict[str, Any]] = []
    golden_traces: List[Dict[str, Any]] = []
    skipped_unparseable = 0

    logger.info("Filtering outputs and querying Teacher for critiques...")

    for result in tqdm(generation_results, desc="Processing outputs"):
        if result.status != "ok" or result.output_text is None:
            continue

        idx = result.source_index
        actor_text = result.output_text
        ground_truth = dataset[idx]["answer"]
        question = dataset[idx]["question"]

        answer_comparison = evaluate_answer_text(actor_text, ground_truth)
        if answer_comparison.status == "unparseable_prediction":
            skipped_unparseable += 1
            logger.warning(
                f"Skipping source index {idx}: could not parse final answer from actor output"
            )
            continue

        is_correct = answer_comparison.is_correct

        if not is_correct:
            # It's a failure - get Teacher critique
            feedback = get_teacher_critique(
                client, question, actor_text, ground_truth, teacher_model
            )

            if feedback:
                correction_traces.append(
                    {
                        "type": "correction",
                        "question": question,
                        "wrong_draft": actor_text,
                        "draft_answer": answer_comparison.predicted_answer,
                        "ground_truth_answer": answer_comparison.ground_truth_answer,
                        "critique": feedback["critique"],
                        "correction": feedback["correction"],
                    }
                )
        else:
            # It's a success - keep as golden trace
            golden_traces.append(
                {
                    "type": "golden",
                    "question": question,
                    "answer": ground_truth,
                    "ground_truth_answer": answer_comparison.ground_truth_answer,
                }
            )

        # Early stopping if we have enough samples
        target_corrections = int(num_samples * mix_ratio)
        target_golden = num_samples - target_corrections

        if (
            len(correction_traces) >= target_corrections
            and len(golden_traces) >= target_golden
        ):
            logger.info("Reached target sample counts, stopping early")
            break

    # 5. Balance the dataset according to mix_ratio
    target_corrections = int(num_samples * mix_ratio)
    target_golden = num_samples - target_corrections

    # Trim to target counts
    correction_traces = correction_traces[:target_corrections]
    golden_traces = golden_traces[:target_golden]

    # Combine traces
    lazarus_traces = correction_traces + golden_traces

    logger.info(f"Final dataset composition:")
    logger.info(f"  - Correction traces: {len(correction_traces)}")
    logger.info(f"  - Golden traces: {len(golden_traces)}")
    logger.info(f"  - Total: {len(lazarus_traces)}")

    # 6. Save
    os.makedirs("data/processed", exist_ok=True)
    output_path = "data/processed/lazarus_traces.json"

    with open(output_path, "w") as f:
        json.dump(lazarus_traces, f, indent=2)

    logger.info(f"Saved {len(lazarus_traces)} traces to {output_path}")

    # Save statistics
    stats = {
        "total_processed": generation_summary["successful"],
        "correction_traces": len(correction_traces),
        "golden_traces": len(golden_traces),
        "skipped_unparseable": skipped_unparseable,
        "mix_ratio_actual": len(correction_traces) / len(lazarus_traces)
        if lazarus_traces
        else 0,
        "generation": generation_summary,
        "config": {
            "target_samples": num_samples,
            "target_mix_ratio": mix_ratio,
            "teacher_model": teacher_model,
        },
    }
    stats_path = "data/processed/generation_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Saved generation statistics to {stats_path}")


if __name__ == "__main__":
    main()
