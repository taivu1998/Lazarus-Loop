from dataclasses import dataclass
from typing import Optional, Tuple

from datasets import Dataset


@dataclass(frozen=True)
class TrainingMode:
    enable_validation: bool
    enable_early_stopping: bool
    validation_split_ratio: float


def resolve_training_mode(config: dict) -> TrainingMode:
    training = config["training"]
    return TrainingMode(
        enable_validation=bool(training.get("enable_validation", False)),
        enable_early_stopping=bool(training.get("enable_early_stopping", False)),
        validation_split_ratio=float(training.get("validation_split_ratio", 0.0)),
    )


def split_training_dataset(
    dataset: Dataset, validation_split_ratio: float, seed: int
) -> Tuple[Dataset, Optional[Dataset]]:
    if validation_split_ratio <= 0.0:
        return dataset, None

    if len(dataset) < 2:
        raise ValueError(
            "Validation split requested, but the dataset has fewer than 2 examples"
        )

    split = dataset.train_test_split(test_size=validation_split_ratio, seed=seed)
    return split["train"], split["test"]
