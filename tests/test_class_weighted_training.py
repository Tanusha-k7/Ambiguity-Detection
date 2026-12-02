import unittest
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_class_weighted import (
    CLASS_IDS,
    calculate_class_weights,
    compute_classification_metrics,
    create_grouped_splits,
    prepare_output_directory,
)


class ClassWeightedTrainingTests(unittest.TestCase):
    def test_stratified_group_splits_include_all_classes_without_group_leakage(self):
        rows = []
        for label_id in CLASS_IDS:
            for sample_id in range(25):
                rows.append(
                    {
                        "text": f"unique sentence for class {label_id} sample {sample_id}",
                        "label_id": label_id,
                    }
                )

        frame = pd.DataFrame(rows)
        train_indices, validation_indices, test_indices = create_grouped_splits(frame)
        splits = [set(train_indices), set(validation_indices), set(test_indices)]
        self.assertFalse(splits[0] & splits[1])
        self.assertFalse(splits[0] & splits[2])
        self.assertFalse(splits[1] & splits[2])

        for indices in (train_indices, validation_indices, test_indices):
            self.assertEqual(set(frame.iloc[indices]["label_id"]), set(CLASS_IDS))

    def test_class_weights_are_calculated_from_supplied_training_labels(self):
        labels = np.array([0] * 2 + [1] * 4 + [2] * 6 + [3] * 8 + [4] * 10 + [5] * 20)
        counts, weights = calculate_class_weights(labels)

        self.assertEqual(counts.tolist(), [2, 4, 6, 8, 10, 20])
        self.assertAlmostEqual(float(weights[0]), len(labels) / (6 * 2), places=6)
        self.assertGreater(float(weights[0]), float(weights[5]))

    def test_validation_metrics_include_all_six_classes_and_confusion_cells(self):
        labels = np.array([0, 1, 2, 3, 4, 5])
        logits = np.eye(6, dtype=np.float32)
        metrics = compute_classification_metrics(logits, labels)

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["f1_macro"], 1.0)
        for label_id in CLASS_IDS:
            self.assertEqual(metrics[f"class_{label_id}_recall"], 1.0)
            self.assertEqual(metrics[f"cm_true_{label_id}_pred_{label_id}"], 1)

    def test_only_matching_split_manifest_can_be_reused_after_interruption(self):
        manifest = {"seed": 42, "test_indices": [1, 2, 3]}
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "model"
            prepare_output_directory(output_dir, manifest)
            (output_dir / "training.log").write_text(
                "run 1 interrupted",
                encoding="utf-8",
            )
            prepare_output_directory(output_dir, manifest)

            with (output_dir / "unexpected.bin").open("wb") as file:
                file.write(b"do not overwrite")
            with self.assertRaises(FileExistsError):
                prepare_output_directory(output_dir, manifest)

            with (output_dir / "split_manifest.json").open(
                "r", encoding="utf-8"
            ) as file:
                self.assertEqual(json.load(file), manifest)


if __name__ == "__main__":
    unittest.main()
