"""
Day 3: The "Compute Injection" Experiment.

This script implements the full evaluation pipeline:
1. Run on GSM8K Test Set
2. Compare Pass@1 (Standard) vs Pass@Refined (Forced <|wait|>)
3. Calculate key metrics:
   - Delta Accuracy: (Pass@Refined - Pass@1)
   - Self-Correction Rate: How often <|wait|> fixes a wrong answer
   - False Positive Rate: How often <|wait|> breaks a correct answer
"""

import sys
import os
import json
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass
from datasets import load_dataset
from tqdm import tqdm
import torch

sys.path.append(os.getcwd())
from src.answers import check_answer, extract_answer
from src.config_parser import parse_args_and_merge
from src.evaluation_utils import (
    GenerationRecord,
    decode_new_tokens,
    extract_refined_body,
    prepare_draft_for_refinement,
    strip_terminal_markers,
)
from src.utils import setup_logger, seed_everything
from src.model import load_model_and_tokenizer

logger = setup_logger("Evaluator")

@dataclass
class EvaluationResult:
    """Stores the result of evaluating a single example."""

    question: str
    ground_truth: str
    draft_response: str
    draft_answer: Optional[str]
    draft_correct: bool
    refined_response: Optional[str] = None
    refined_answer: Optional[str] = None
    refined_correct: Optional[bool] = None


@dataclass
class EvaluationMetrics:
    """Aggregated evaluation metrics."""

    total_examples: int = 0
    pass_at_1: int = 0  # Correct on first try
    pass_at_refined: int = 0  # Correct after <|wait|> injection

    # Detailed breakdown
    stayed_correct: int = 0  # Was correct, stayed correct after <|wait|>
    stayed_wrong: int = 0  # Was wrong, stayed wrong after <|wait|>
    fixed: int = 0  # Was wrong, became correct after <|wait|>
    broken: int = 0  # Was correct, became wrong after <|wait|>

    def compute_rates(self) -> Dict[str, float]:
        """Compute all evaluation rates."""
        total = self.total_examples if self.total_examples > 0 else 1

        # Accuracy metrics
        accuracy_at_1 = self.pass_at_1 / total
        accuracy_at_refined = self.pass_at_refined / total
        delta_accuracy = accuracy_at_refined - accuracy_at_1

        # Self-correction rate: Of problems initially wrong, how many did <|wait|> fix?
        initially_wrong = self.fixed + self.stayed_wrong
        self_correction_rate = (
            self.fixed / initially_wrong if initially_wrong > 0 else 0.0
        )

        # False positive rate: Of problems initially correct, how many did <|wait|> break?
        initially_correct = self.stayed_correct + self.broken
        false_positive_rate = (
            self.broken / initially_correct if initially_correct > 0 else 0.0
        )

        return {
            "total_examples": self.total_examples,
            "accuracy_at_1": accuracy_at_1,
            "accuracy_at_refined": accuracy_at_refined,
            "delta_accuracy": delta_accuracy,
            "self_correction_rate": self_correction_rate,
            "false_positive_rate": false_positive_rate,
            "breakdown": {
                "stayed_correct": self.stayed_correct,
                "stayed_wrong": self.stayed_wrong,
                "fixed": self.fixed,
                "broken": self.broken,
            },
        }


def generate_response(
    model,
    tokenizer,
    question: str,
    device: str = "cuda",
    max_new_tokens: int = 512,
) -> GenerationRecord:
    """Generate a standard response (System 1)."""
    messages = [{"role": "user", "content": question}]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy decoding for reproducibility
            pad_token_id=tokenizer.pad_token_id,
        )

    continuation = decode_new_tokens(
        tokenizer, inputs, outputs, skip_special_tokens=False
    )
    continuation = strip_terminal_markers(continuation)
    return GenerationRecord(
        prompt_text=prompt_text,
        continuation_text=continuation,
        parsed_answer=extract_answer(continuation),
        metadata={"mode": "draft"},
    )


def generate_refined_response(
    model,
    tokenizer,
    question: str,
    draft_response: str,
    special_token: str = "<|wait|>",
    device: str = "cuda",
    max_new_tokens: int = 512,
) -> GenerationRecord:
    """
    Generate a refined response by injecting <|wait|> token (System 2).
    Forces the model to critique and potentially correct its draft.
    """
    messages = [{"role": "user", "content": question}]

    # Build the forced prompt: question + draft + <|wait|>
    base_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    draft_only = prepare_draft_for_refinement(draft_response)

    # Append draft and trigger token
    forced_prompt = f"{base_prompt}{draft_only} {special_token}".rstrip()

    inputs = tokenizer(forced_prompt, return_tensors="pt", add_special_tokens=False).to(
        device
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    continuation = decode_new_tokens(
        tokenizer, inputs, outputs, skip_special_tokens=False
    )
    correction = extract_refined_body(continuation, special_token)
    return GenerationRecord(
        prompt_text=forced_prompt,
        continuation_text=correction,
        parsed_answer=extract_answer(correction),
        metadata={"mode": "refined", "special_token": special_token},
    )


def evaluate_single(
    model,
    tokenizer,
    question: str,
    ground_truth: str,
    special_token: str,
    device: str = "cuda",
    max_new_tokens: int = 512,
) -> EvaluationResult:
    """Evaluate a single example with both standard and refined generation."""

    # Mode A: Standard Generation (System 1)
    draft_record = generate_response(
        model, tokenizer, question, device, max_new_tokens=max_new_tokens
    )
    draft_response = draft_record.continuation_text
    draft_answer = draft_record.parsed_answer
    draft_correct = check_answer(draft_answer, ground_truth)

    # Mode B: Forced Correction (System 2)
    refined_record = generate_refined_response(
        model,
        tokenizer,
        question,
        draft_response,
        special_token,
        device,
        max_new_tokens=max_new_tokens,
    )
    refined_response = refined_record.continuation_text
    refined_answer = refined_record.parsed_answer
    refined_correct = check_answer(refined_answer, ground_truth)

    return EvaluationResult(
        question=question,
        ground_truth=ground_truth,
        draft_response=draft_response,
        draft_answer=draft_answer,
        draft_correct=draft_correct,
        refined_response=refined_response,
        refined_answer=refined_answer,
        refined_correct=refined_correct,
    )


def run_evaluation(
    model,
    tokenizer,
    dataset,
    special_token: str,
    max_samples: Optional[int] = None,
    device: str = "cuda",
    max_new_tokens: int = 512,
) -> Tuple[EvaluationMetrics, List[EvaluationResult]]:
    """Run full evaluation on the dataset."""

    metrics = EvaluationMetrics()
    results = []

    # Limit samples if specified
    eval_data = (
        dataset
        if max_samples is None
        else dataset.select(range(min(max_samples, len(dataset))))
    )

    logger.info(f"Evaluating {len(eval_data)} examples...")

    for example in tqdm(eval_data, desc="Evaluating"):
        result = evaluate_single(
            model,
            tokenizer,
            example["question"],
            example["answer"],
            special_token,
            device,
            max_new_tokens,
        )
        results.append(result)

        # Update metrics
        metrics.total_examples += 1

        if result.draft_correct:
            metrics.pass_at_1 += 1

        if result.refined_correct:
            metrics.pass_at_refined += 1

        # Categorize the outcome
        if result.draft_correct and result.refined_correct:
            metrics.stayed_correct += 1
        elif result.draft_correct and not result.refined_correct:
            metrics.broken += 1
        elif not result.draft_correct and result.refined_correct:
            metrics.fixed += 1
        else:
            metrics.stayed_wrong += 1

    return metrics, results


def main():
    config = parse_args_and_merge()
    seed_everything(config["project"]["seed"])

    # Check for CUDA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load model
    model_path = os.path.join(config["project"]["output_dir"], "final_model")

    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}. Run training first.")
        return

    logger.info(f"Loading model from {model_path}")

    # Try to load directly from checkpoint first
    try:
        # Check if this is a PEFT/LoRA checkpoint
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer

        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        logger.info("Loaded fine-tuned PEFT model from checkpoint")

    except Exception as e:
        logger.warning(f"Could not load as PEFT model: {e}")
        logger.info("Trying to load base model with adapters...")

        # Fall back to loading base model then attaching adapters
        model, tokenizer = load_model_and_tokenizer(config, inference_mode=True)

        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, model_path)
            logger.info("Loaded LoRA adapters from checkpoint")
        except Exception as e2:
            logger.warning(f"Could not load LoRA adapters: {e2}")
            logger.info("Using base model for evaluation")

    special_token = config["training"].get("special_token", "<|wait|>")
    max_new_tokens = config.get("evaluation", {}).get("max_new_tokens", 512)
    model.eval()

    # Load GSM8K test set
    logger.info("Loading GSM8K test split...")
    test_dataset = load_dataset(
        config["data"]["dataset_name"], config["data"]["subset"], split="test"
    )
    logger.info(f"Loaded {len(test_dataset)} test examples")

    # Run evaluation (limit to 500 for reasonable runtime, or use full set)
    max_eval_samples = config.get("evaluation", {}).get("max_samples", 500)
    logger.info(
        f"Evaluating on {max_eval_samples} samples (set evaluation.max_samples in config for more)"
    )

    metrics, results = run_evaluation(
        model,
        tokenizer,
            test_dataset,
            special_token,
            max_samples=max_eval_samples,
            device=device,
            max_new_tokens=max_new_tokens,
    )

    # Compute and display metrics
    rates = metrics.compute_rates()

    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)
    logger.info(f"Total Examples: {rates['total_examples']}")
    logger.info(f"\nAccuracy Metrics:")
    logger.info(f"  Pass@1 (Standard):    {rates['accuracy_at_1']:.2%}")
    logger.info(f"  Pass@Refined (<|wait|>): {rates['accuracy_at_refined']:.2%}")
    logger.info(f"  Delta Accuracy:       {rates['delta_accuracy']:+.2%}")
    logger.info(f"\nSelf-Correction Analysis:")
    logger.info(f"  Self-Correction Rate: {rates['self_correction_rate']:.2%}")
    logger.info(f"    (Of wrong answers, how many did <|wait|> fix?)")
    logger.info(f"  False Positive Rate:  {rates['false_positive_rate']:.2%}")
    logger.info(f"    (Of correct answers, how many did <|wait|> break?)")
    logger.info(f"\nDetailed Breakdown:")
    logger.info(f"  Stayed Correct: {rates['breakdown']['stayed_correct']}")
    logger.info(f"  Fixed (Wrong -> Correct): {rates['breakdown']['fixed']}")
    logger.info(f"  Broken (Correct -> Wrong): {rates['breakdown']['broken']}")
    logger.info(f"  Stayed Wrong: {rates['breakdown']['stayed_wrong']}")
    logger.info("=" * 60)

    # Save results
    os.makedirs("logs", exist_ok=True)
    results_path = "logs/evaluation_results.json"

    output = {
        "metrics": rates,
        "config": {
            "model_path": model_path,
            "special_token": special_token,
            "max_samples": max_eval_samples,
            "max_new_tokens": max_new_tokens,
        },
        "examples": [
            {
                "question": r.question[:100] + "..."
                if len(r.question) > 100
                else r.question,
                "ground_truth_answer": r.ground_truth.split("####")[-1].strip()
                if "####" in r.ground_truth
                else r.ground_truth,
                "draft_response": r.draft_response,
                "draft_answer": r.draft_answer,
                "draft_correct": r.draft_correct,
                "refined_response": r.refined_response,
                "refined_answer": r.refined_answer,
                "refined_correct": r.refined_correct,
            }
            for r in results[: config.get("evaluation", {}).get("save_examples", 50)]
        ],
    }

    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"\nResults saved to {results_path}")

    # Print some interesting examples
    logger.info("\n" + "=" * 60)
    logger.info("EXAMPLE CORRECTIONS (Fixed by <|wait|>)")
    logger.info("=" * 60)

    fixed_examples = [r for r in results if not r.draft_correct and r.refined_correct][
        :3
    ]
    for i, ex in enumerate(fixed_examples):
        logger.info(f"\nExample {i + 1}:")
        logger.info(f"  Question: {ex.question[:80]}...")
        logger.info(
            f"  Ground Truth: {ex.ground_truth.split('####')[-1].strip() if '####' in ex.ground_truth else ex.ground_truth}"
        )
        logger.info(f"  Draft Answer: {ex.draft_answer} (WRONG)")
        logger.info(f"  Refined Answer: {ex.refined_answer} (CORRECT)")


if __name__ == "__main__":
    main()
