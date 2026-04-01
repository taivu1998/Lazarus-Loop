"""
Day 2: The Alignment Run (SFT).
Teaches the model: If I see <|wait|>, I must critique and fix the previous text.

Key Implementation Details:
- Uses custom LazarusDataCollator for response-masked loss
- Correction traces: Only learns critique + correction (masks the wrong draft)
- Golden traces: Standard SFT on correct answers (prevents always-critique behavior)
"""

import sys
import os
import json
import torch
from typing import Optional

# TRL imports - use SFTConfig for modern TRL API
try:
    from trl import SFTTrainer, SFTConfig

    USE_SFT_CONFIG = True
except ImportError:
    # Fallback for older TRL versions
    from trl import SFTTrainer
    from transformers import TrainingArguments

    USE_SFT_CONFIG = False

from transformers import EarlyStoppingCallback

sys.path.append(os.getcwd())
from src.config_parser import parse_args_and_merge
from src.model import load_model_and_tokenizer, validate_model_setup
from src.dataset import LazarusDatasetBuilder
from src.collator import LazarusDataCollator
from src.training_utils import resolve_training_mode, split_training_dataset
from src.utils import setup_logger, seed_everything

logger = setup_logger("Trainer")


def get_training_args(config: dict, has_eval: bool, enable_early_stopping: bool):
    """
    Create training arguments compatible with the installed TRL version.
    Modern TRL uses SFTConfig, older versions use TrainingArguments.
    """
    # Common arguments
    common_args = {
        "output_dir": config["project"]["output_dir"],
        "logging_dir": config["project"].get("logging_dir", "./logs"),
        "per_device_train_batch_size": config["training"]["batch_size"],
        "per_device_eval_batch_size": config["training"]["batch_size"],
        "gradient_accumulation_steps": config["training"]["grad_accumulation_steps"],
        "learning_rate": config["training"]["learning_rate"],
        "num_train_epochs": config["training"]["num_epochs"],
        "warmup_steps": config["training"].get("warmup_steps", 50),
        "weight_decay": config["training"].get("weight_decay", 0.01),
        "lr_scheduler_type": config["training"].get("lr_scheduler_type", "linear"),
        "optim": config["training"]["optim"],
        "logging_steps": config["training"]["logging_steps"],
        "save_strategy": "epoch",
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "fp16": torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        "report_to": "wandb",
        "run_name": config["project"]["name"],
        "seed": config["project"]["seed"],
        "dataloader_pin_memory": True,
        "remove_unused_columns": False,  # Keep trace_type column for collator
        "do_eval": has_eval,
        "eval_strategy": "epoch" if has_eval else "no",
        "save_strategy": "epoch",
        "load_best_model_at_end": enable_early_stopping,
        "metric_for_best_model": "eval_loss" if enable_early_stopping else None,
        "greater_is_better": False if enable_early_stopping else None,
    }

    if USE_SFT_CONFIG:
        # Modern TRL API - use SFTConfig
        logger.info("Using SFTConfig (TRL >= 0.12)")
        return SFTConfig(
            **common_args,
            max_length=config["model"]["max_seq_length"],
            dataset_text_field="text",
            packing=False,
        )
    else:
        # Legacy TRL API - use TrainingArguments
        logger.info("Using TrainingArguments (TRL < 0.12)")
        return TrainingArguments(**common_args)


def main():
    config = parse_args_and_merge()
    seed_everything(config["project"]["seed"])

    # 1. Setup Model
    logger.info("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(config)

    # Validate model setup
    special_token = config["training"]["special_token"]
    logger.info(f"Validating model setup for special token: {special_token}")
    if not validate_model_setup(tokenizer, model, special_token):
        logger.error("Model setup validation failed!")
        raise ValueError(
            f"Model setup validation failed for special token: {special_token}"
        )
    logger.info("Model setup validation passed!")

    # 2. Load Data
    data_path = "data/processed/lazarus_traces.json"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Run 'make data' first to generate {data_path}")

    with open(data_path, "r") as f:
        mixed_data = json.load(f)

    logger.info(f"Loaded {len(mixed_data)} traces from {data_path}")

    special_token = config["training"]["special_token"]
    builder = LazarusDatasetBuilder(tokenizer, special_token=special_token)
    prepared_dataset = builder.prepare_dataset(mixed_data)

    training_mode = resolve_training_mode(config)
    train_dataset, eval_dataset = split_training_dataset(
        prepared_dataset,
        training_mode.validation_split_ratio if training_mode.enable_validation else 0.0,
        config["project"]["seed"],
    )
    has_eval = eval_dataset is not None
    logger.info(
        f"Prepared training split: train={len(train_dataset)}"
        + (f", eval={len(eval_dataset)}" if has_eval else ", eval=disabled")
    )

    # 3. Response Masking (The "Secret Sauce")
    # Custom collator handles both trace types:
    # - Correction traces: Masks everything BEFORE <|wait|>
    # - Golden traces: Standard instruction-following masking
    collator = LazarusDataCollator(
        tokenizer=tokenizer,
        special_token=special_token,
    )

    # 4. Training Arguments
    training_args = get_training_args(
        config,
        has_eval=has_eval,
        enable_early_stopping=training_mode.enable_early_stopping,
    )

    # 5. Initialize Trainer
    trainer_kwargs = {
        "model": model,
        "train_dataset": train_dataset,
        "data_collator": collator,
        "args": training_args,
    }
    if has_eval:
        trainer_kwargs["eval_dataset"] = eval_dataset

    # Handle tokenizer/processing_class naming difference between TRL versions
    if USE_SFT_CONFIG:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
        trainer_kwargs["dataset_text_field"] = "text"
        trainer_kwargs["max_seq_length"] = config["model"]["max_seq_length"]

    trainer = SFTTrainer(**trainer_kwargs)

    # Log training info
    logger.info(f"Training config:")
    logger.info(f"  - Batch size: {config['training']['batch_size']}")
    logger.info(
        f"  - Gradient accumulation: {config['training']['grad_accumulation_steps']}"
    )
    logger.info(
        f"  - Effective batch size: {config['training']['batch_size'] * config['training']['grad_accumulation_steps']}"
    )
    logger.info(f"  - Learning rate: {config['training']['learning_rate']}")
    logger.info(f"  - Epochs: {config['training']['num_epochs']}")
    logger.info(f"  - Max sequence length: {config['model']['max_seq_length']}")

    # Add early stopping if configured
    early_stopping_patience = config["training"].get("early_stopping_patience", 0)
    if training_mode.enable_early_stopping:
        early_stopping_threshold = config["training"].get(
            "early_stopping_threshold", 0.01
        )
        logger.info(
            f"Early stopping enabled: patience={early_stopping_patience}, threshold={early_stopping_threshold}"
        )
        trainer.add_callback(
            EarlyStoppingCallback(
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=early_stopping_threshold,
                )
            )

    # 6. Train
    logger.info("Starting SFT training...")
    trainer.train()

    # 7. Save Artifacts
    save_path = os.path.join(config["project"]["output_dir"], "final_model")
    os.makedirs(save_path, exist_ok=True)

    # Save model
    model.save_pretrained(save_path)

    # Save tokenizer with special tokens
    tokenizer.save_pretrained(save_path)

    # Explicitly save added tokens for deployment compatibility
    special_token = config["training"]["special_token"]
    added_tokens_info = {
        "special_token": special_token,
        "special_token_id": tokenizer.convert_tokens_to_ids(special_token)
        if special_token in tokenizer.get_vocab()
        else None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    added_tokens_file = os.path.join(save_path, "special_tokens_info.json")
    with open(added_tokens_file, "w") as f:
        json.dump(added_tokens_info, f, indent=2)

    logger.info(f"Model saved to {save_path}")
    logger.info(f"Special tokens info saved to {added_tokens_file}")

    # Save training config for reproducibility
    config_save_path = os.path.join(save_path, "training_config.json")
    with open(config_save_path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Training config saved to {config_save_path}")


if __name__ == "__main__":
    main()
