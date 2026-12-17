from __future__ import annotations

import csv
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from aigid_robustness.attack_runner import AttackSpec, run_attacks
from aigid_robustness.manifest import ManifestRow
from aigid_robustness.transfer_runner import (
    TransferScoreRecord,
    aggregate_transfer_metrics,
    load_artifact_records,
    load_whitebox_attack_scores,
    regenerate_artifacts,
    score_transfer_artifacts,
    write_dataclass_csv,
)

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / "tmp" / "tests"
TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


class MeanLogitDetector:
    name = "mean-logit-detector"
    device = torch.device("cpu")

    def image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
        return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) / 255.0

    def forward_logits(self, image_tensor: torch.Tensor) -> torch.Tensor:
        return (image_tensor.mean(dim=(1, 2, 3)) - 0.25) * 20.0


class TransferRunnerTests(unittest.TestCase):
    def _create_whitebox_fixture(
        self, root: Path
    ) -> tuple[ManifestRow, Path, list[object]]:
        image_path = root / "synthetic.png"
        Image.new("RGB", (8, 8), color=(204, 204, 204)).save(image_path)
        row = ManifestRow(
            "synthetic:1", image_path, 1, "unit-generator", "test", "unit"
        )
        detector = MeanLogitDetector()
        with Image.open(image_path) as source:
            clean = detector.image_to_tensor(source)
        baseline = float(torch.sigmoid(detector.forward_logits(clean)).item())
        records = run_attacks(
            [row],
            detector,
            {row.image_id: baseline},
            threshold=0.5,
            specs=[
                AttackSpec(
                    attack_id="fgsm_e8",
                    method="fgsm",
                    epsilon_255=8,
                    epsilon=8.0 / 255.0,
                    steps=1,
                    step_size=8.0 / 255.0,
                    random_start=False,
                )
            ],
            global_seed=9,
        )
        csv_path = root / "attack_scores.csv"
        rows = [asdict(record) for record in records]
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return row, csv_path, records

    def test_regeneration_matches_saved_hash_and_uses_windows_safe_name(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            row, csv_path, _ = self._create_whitebox_fixture(root)
            saved = load_whitebox_attack_scores(csv_path)

            artifacts = regenerate_artifacts(
                [row], MeanLogitDetector(), saved, root / "artifacts"
            )

            self.assertEqual(len(artifacts), 1)
            self.assertTrue(artifacts[0].hash_verified)
            self.assertTrue(artifacts[0].whitebox_hash_match)
            self.assertEqual(
                artifacts[0].artifact_sha256,
                artifacts[0].expected_artifact_sha256,
            )
            self.assertNotIn(":", Path(artifacts[0].artifact_path).name)
            self.assertTrue(Path(artifacts[0].artifact_path).is_file())

            index = root / "artifacts.csv"
            write_dataclass_csv(artifacts, index)
            self.assertEqual(load_artifact_records(index), artifacts)

    def test_hash_mismatch_stops_before_artifact_write(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            row, csv_path, _ = self._create_whitebox_fixture(root)
            saved = load_whitebox_attack_scores(csv_path)
            corrupted = [replace(saved[0], artifact_sha256="0" * 64)]
            artifact_dir = root / "artifacts"

            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                regenerate_artifacts(
                    [row], MeanLogitDetector(), corrupted, artifact_dir
                )

            self.assertEqual(list(artifact_dir.iterdir()), [])

    def test_new_lineage_can_record_a_whitebox_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            row, csv_path, _ = self._create_whitebox_fixture(root)
            saved = load_whitebox_attack_scores(csv_path)
            corrupted = [replace(saved[0], artifact_sha256="0" * 64)]

            artifacts = regenerate_artifacts(
                [row],
                MeanLogitDetector(),
                corrupted,
                root / "artifacts",
                require_whitebox_hash_match=False,
            )

            self.assertFalse(artifacts[0].whitebox_hash_match)
            self.assertTrue(artifacts[0].hash_verified)
            self.assertNotEqual(
                artifacts[0].artifact_sha256,
                artifacts[0].expected_artifact_sha256,
            )

    def test_target_baseline_error_is_excluded_from_primary_denominator(self) -> None:
        common = {
            "generator": "g",
            "source_detector": "source",
            "target_detector": "target",
            "attack_id": "fgsm_e1",
            "method": "fgsm",
            "epsilon_255": 1,
            "artifact_path": "unused.png",
            "artifact_sha256": "a" * 64,
            "source_clean_correct": True,
            "source_whitebox_success": True,
            "target_threshold": 0.5,
            "target_adversarial_logit": -1.0,
            "target_adversarial_score": 0.2,
            "target_score_decrease": 0.7,
            "runtime_ms": 1.0,
        }
        records = [
            TransferScoreRecord(
                image_id="joint",
                target_baseline_clean_score=0.9,
                target_current_clean_score=0.9,
                target_clean_correct=True,
                target_success=True,
                **common,
            ),
            TransferScoreRecord(
                image_id="target-clean-error",
                target_baseline_clean_score=0.1,
                target_current_clean_score=0.1,
                target_clean_correct=False,
                target_success=False,
                **common,
            ),
        ]

        metrics = aggregate_transfer_metrics(records)
        overall = next(record for record in metrics if record.generator == "all")

        self.assertEqual(overall.source_attacked_count, 2)
        self.assertEqual(overall.intersection_count, 1)
        self.assertEqual(overall.success_count, 1)
        self.assertEqual(overall.transfer_asr, 1.0)

    def test_target_scoring_verifies_clean_baseline_and_uses_fixed_artifact(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            row, csv_path, _ = self._create_whitebox_fixture(root)
            detector = MeanLogitDetector()
            artifacts = regenerate_artifacts(
                [row],
                detector,
                load_whitebox_attack_scores(csv_path),
                root / "artifacts",
            )
            with Image.open(row.path) as source:
                clean = detector.image_to_tensor(source)
            baseline = float(torch.sigmoid(detector.forward_logits(clean)).item())

            scores = score_transfer_artifacts(
                artifacts,
                detector,
                {row.image_id: baseline},
                target_threshold=0.5,
            )

            self.assertEqual(len(scores), 1)
            self.assertTrue(scores[0].target_clean_correct)
            self.assertEqual(scores[0].artifact_sha256, artifacts[0].artifact_sha256)


if __name__ == "__main__":
    unittest.main()
