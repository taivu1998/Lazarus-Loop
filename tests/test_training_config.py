import unittest

from datasets import Dataset

from src.config_parser import apply_config_defaults, validate_config
from src.training_utils import resolve_training_mode, split_training_dataset


class TrainingConfigTests(unittest.TestCase):
    def test_early_stopping_requires_validation(self):
        config = {
            "project": {"output_dir": "./checkpoints"},
            "training": {
                "special_token": "<|wait|>",
                "enable_validation": False,
                "validation_split_ratio": 0.0,
                "enable_early_stopping": True,
                "early_stopping_patience": 3,
            },
            "evaluation": {},
        }

        with self.assertRaises(ValueError):
            validate_config(apply_config_defaults(config))

    def test_split_training_dataset_creates_eval_split(self):
        dataset = Dataset.from_dict(
            {
                "text": ["a", "b", "c", "d"],
                "trace_type": ["golden", "golden", "correction", "correction"],
            }
        )

        train_dataset, eval_dataset = split_training_dataset(
            dataset, validation_split_ratio=0.25, seed=42
        )

        self.assertEqual(len(train_dataset), 3)
        self.assertEqual(len(eval_dataset), 1)

    def test_resolve_training_mode_uses_config_flags(self):
        config = {
            "training": {
                "enable_validation": True,
                "enable_early_stopping": True,
                "validation_split_ratio": 0.1,
            }
        }

        mode = resolve_training_mode(config)

        self.assertTrue(mode.enable_validation)
        self.assertTrue(mode.enable_early_stopping)
        self.assertEqual(mode.validation_split_ratio, 0.1)


if __name__ == "__main__":
    unittest.main()
