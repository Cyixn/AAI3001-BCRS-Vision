import tempfile
import unittest
from pathlib import Path

from bcrs_vision.training import TrainingConfig, train_detector


class TrainingTests(unittest.TestCase):
    def test_missing_dataset_is_rejected_before_training_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "dataset.yaml"
            with self.assertRaisesRegex(FileNotFoundError, "Dataset configuration"):
                train_detector(TrainingConfig(data=missing))


if __name__ == "__main__":
    unittest.main()
