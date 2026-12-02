import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from src import training, training_dataset
from src.training_schemas import TrainingRequest


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.datasets = root / "datasets"
        self.models = root / "models"
        self.models.mkdir()
        self.base = self.models / "base.pt"
        self.base.write_bytes(b"test checkpoint")
        self.dataset = self.datasets / "sample"
        self.dataset.mkdir(parents=True)
        self.entries = []
        for index, (split, label) in enumerate(
            [("train", "apple"), ("train", "orange"), ("val", "apple"), ("val", "orange")]
        ):
            filename = f"{index}.png"
            Image.new("RGB", (32, 32), (index * 50, 0, 0)).save(self.dataset / filename)
            self.entries.append({"file": filename, "label": label, "split": split})
        self.write_manifest()
        for target, value in [
            ("src.training_dataset.DATASETS_DIR", self.datasets),
            ("src.training.TRAINING_DIR", root / "runs"),
            ("src.training.MODELS_DIR", self.models),
        ]:
            self.enterContext(patch(target, value))
        self.request = TrainingRequest(model_name="base.pt", dataset="sample", epochs=1)

    def write_manifest(self):
        (self.dataset / "labels.json").write_text(
            json.dumps({"images": self.entries}), encoding="utf-8"
        )

    def fake_start(self):
        with (
            patch("src.training.resolve_model", return_value=self.base),
            patch("src.training.load_model", return_value=SimpleNamespace(task="classify")),
            patch("src.training.subprocess.Popen", return_value=SimpleNamespace(pid=os.getpid())),
        ):
            return training.start_training(self.request)

    def test_prepares_split_folders_and_preserves_labels(self):
        details = training_dataset.list_datasets()[0]
        self.assertEqual(details.classes, ["apple", "orange"])
        self.assertEqual((details.train_count, details.val_count), (2, 2))
        output = self.dataset.parent / "prepared"
        training_dataset.prepare_dataset("sample", output)
        for index, entry in enumerate(self.entries):
            self.assertTrue(
                (output / entry["split"] / entry["label"] / f"{index:06d}.png").is_file()
            )

    def test_rejects_invalid_paths_labels_and_split_leakage(self):
        for filename in ["../0.png", "/0.png", "images\\0.png"]:
            with self.subTest(filename=filename):
                with self.assertRaises(training_dataset.DatasetError):
                    training_dataset.image_path(self.dataset, filename)
        self.entries[0]["label"] = "../escape"
        self.write_manifest()
        self.assertIsNotNone(training_dataset.list_datasets()[0].error)
        self.entries[0]["label"] = "apple"
        self.entries[2]["file"] = self.entries[0]["file"]
        self.write_manifest()
        with self.assertRaisesRegex(training_dataset.DatasetError, "more than once"):
            training_dataset.read_dataset("sample")
        self.entries[2]["file"] = "2.png"
        (self.dataset / "2.png").write_bytes((self.dataset / "0.png").read_bytes())
        self.write_manifest()
        with self.assertRaisesRegex(training_dataset.DatasetError, "both train and val"):
            training_dataset.read_dataset("sample")

    def test_requires_each_class_in_validation_and_reports_corrupt_images(self):
        self.entries.pop()
        self.write_manifest()
        with self.assertRaisesRegex(training_dataset.DatasetError, "Every class"):
            training_dataset.read_dataset("sample")
        self.entries.append({"file": "3.png", "label": "orange", "split": "val"})
        (self.dataset / "3.png").write_bytes(b"not an image")
        self.write_manifest()
        with self.assertRaisesRegex(training_dataset.DatasetError, "Cannot decode"):
            training_dataset.prepare_dataset("sample", self.datasets / "prepared")

    def test_single_job_and_interrupted_process_are_persisted(self):
        job = self.fake_start()
        with self.assertRaises(training.TrainingConflict):
            self.fake_start()
        with training.job_database(training.TRAINING_DIR) as connection:
            connection.execute("UPDATE jobs SET process_started = 0 WHERE id = ?", (job.id,))
        interrupted = training.get_job(job.id)
        self.assertEqual(interrupted.status, "failed")
        self.assertIn("stopped unexpectedly", interrupted.error)
        self.assertEqual(training.list_jobs()[0].status, "failed")

    def test_publishes_only_completed_jobs_without_overwriting(self):
        job = self.fake_start()
        with self.assertRaises(training.TrainingConflict):
            training.publish_job(job.id, "custom")
        weights = training.TRAINING_DIR / job.id / "run" / "weights"
        weights.mkdir(parents=True)
        (weights / "best.pt").write_bytes(b"new weights")
        with training.job_database(training.TRAINING_DIR) as connection:
            job.status = "completed"
            training.save_job(connection, job)
        (self.models / "custom.pt").write_bytes(b"original")
        with self.assertRaises(training.TrainingConflict):
            training.publish_job(job.id, "custom")
        self.assertEqual((self.models / "custom.pt").read_bytes(), b"original")
        published = training.publish_job(job.id, "custom-cls")
        self.assertEqual(published.published_model, "custom-cls.pt")
        self.assertEqual((self.models / "custom-cls.pt").read_bytes(), b"new weights")
        with self.assertRaises(training.TrainingConflict):
            training.publish_job(job.id, "other-name")


if __name__ == "__main__":
    unittest.main()
