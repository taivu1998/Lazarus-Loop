import argparse
import copy
from typing import Any, Dict

import yaml

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def apply_config_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Fill in derived defaults needed by the training and evaluation pipelines."""
    normalized = copy.deepcopy(config)

    project = normalized.setdefault("project", {})
    project.setdefault("output_dir", "./checkpoints")
    project.setdefault("logging_dir", "./logs")

    training = normalized.setdefault("training", {})
    training.setdefault("special_token", "<|wait|>")
    training.setdefault("early_stopping_patience", 0)
    training.setdefault("early_stopping_threshold", 0.01)

    patience = int(training.get("early_stopping_patience", 0) or 0)
    validation_split_ratio = training.get("validation_split_ratio")
    if validation_split_ratio is None:
        validation_split_ratio = 0.05 if patience > 0 else 0.0
    training["validation_split_ratio"] = float(validation_split_ratio)

    enable_validation = training.get("enable_validation")
    if enable_validation is None:
        enable_validation = training["validation_split_ratio"] > 0
    training["enable_validation"] = bool(enable_validation)

    enable_early_stopping = training.get("enable_early_stopping")
    if enable_early_stopping is None:
        enable_early_stopping = patience > 0
    training["enable_early_stopping"] = bool(enable_early_stopping)

    evaluation = normalized.setdefault("evaluation", {})
    evaluation.setdefault("max_samples", 500)
    evaluation.setdefault("save_examples", 50)
    evaluation.setdefault("max_new_tokens", 512)

    return normalized


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate runtime-critical config combinations."""
    training = config.get("training", {})
    project = config.get("project", {})

    special_token = training.get("special_token")
    if not special_token:
        raise ValueError("training.special_token must be a non-empty string")

    output_dir = project.get("output_dir")
    if not output_dir:
        raise ValueError("project.output_dir must be configured")

    validation_split_ratio = float(training.get("validation_split_ratio", 0.0))
    if not 0.0 <= validation_split_ratio < 1.0:
        raise ValueError(
            "training.validation_split_ratio must be between 0.0 and 1.0"
        )

    enable_validation = bool(training.get("enable_validation", False))
    enable_early_stopping = bool(training.get("enable_early_stopping", False))
    patience = int(training.get("early_stopping_patience", 0) or 0)

    if enable_validation and validation_split_ratio <= 0.0:
        raise ValueError(
            "training.enable_validation requires training.validation_split_ratio > 0"
        )

    if not enable_validation and validation_split_ratio > 0.0:
        raise ValueError(
            "training.validation_split_ratio > 0 requires training.enable_validation=true"
        )

    if enable_early_stopping and not enable_validation:
        raise ValueError(
            "training.enable_early_stopping requires training.enable_validation=true"
        )

    if enable_early_stopping and patience <= 0:
        raise ValueError(
            "training.enable_early_stopping requires training.early_stopping_patience > 0"
        )

    return config

def parse_args_and_merge() -> Dict[str, Any]:
    """Parses CLI args and merges them with YAML config (CLI takes precedence)."""
    parser = argparse.ArgumentParser(description="Lazarus Loop Pipeline")
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    
    # Common overrides for quick experiments
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--learning_rate', type=float, help='Override learning rate')
    
    args = parser.parse_args()
    config = load_config(args.config)
    
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        config['training']['learning_rate'] = args.learning_rate

    config = apply_config_defaults(config)
    return validate_config(config)
