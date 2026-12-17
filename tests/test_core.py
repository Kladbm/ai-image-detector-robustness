from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from torchvision.models import resnet50

from aigid_robustness.adapters.cnndetection import (
    CNNDetectionAdapter,
    build_compatible_checkpoint,
)
from aigid_robustness.adapters.community_forensics import CommunityForensicsAdapter
from aigid_robustness.adapters.universalfakedetect import UniversalFakeDetectAdapter
from aigid_robustness.attack_runner import (
    AttackSpec,
    aggregate_attack_metrics,
    run_attacks,
    select_attack_rows,
)
from aigid_robustness.attacks import AttackConfig, generate_evasion, linf_distance
from aigid_robustness.features import extract_classical_features
from aigid_robustness.manifest import (
    ManifestRow,
    collect_file_hashes,
    dataset_sha256,
    load_manifest,
    validate_no_cross_split_leakage,
)
from aigid_robustness.metrics import calibrate_threshold, compute_binary_metrics
from aigid_robustness.runner import evaluate_scores, score_manifest
from aigid_robustness.transforms import apply_condition, condition_id

TEST_TEMP_ROOT = Path(__file__).resolve().parents[1] / "tmp" / "tests"
TEST_TEMP_ROOT.mkdir(parents=True, exist_ok=True)


class TransformTests(unittest.TestCase):
    def setUp(self) -> None:
        array = np.zeros((80, 120, 3), dtype=np.uint8)
        array[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :]
        array[:, :, 1] = 90
        array[:, :, 2] = np.arange(80, dtype=np.uint8)[:, None]
        self.image = Image.fromarray(array, mode="RGB")

    def test_clean_returns_independent_rgb_image(self) -> None:
        result = apply_condition(self.image, {"name": "clean"})
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, self.image.size)
        self.assertIsNot(result, self.image)

    def test_downscale_preserves_aspect_ratio(self) -> None:
        result = apply_condition(self.image, {"name": "downscale", "short_side": 40})
        self.assertEqual(result.size, (60, 40))

    def test_chain_identifier_is_stable(self) -> None:
        condition = {
            "name": "chain",
            "steps": [
                {"name": "center_crop", "fraction": 0.7},
                {"name": "jpeg", "quality": 30},
            ],
        }
        self.assertEqual(condition_id(condition), "crop_0.7__jpeg_q30")

    def test_feature_extraction_is_finite(self) -> None:
        features = extract_classical_features(self.image)
        self.assertEqual(len(features), 10)
        self.assertTrue(all(np.isfinite(value) for value in features.values()))


class ManifestTests(unittest.TestCase):
    def test_valid_manifest_loads(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            image_path = root / "sample.png"
            self._write_image(image_path)
            manifest_path = root / "manifest.csv"
            self._write_manifest(
                manifest_path,
                [
                    {
                        "image_id": "sample",
                        "path": "sample.png",
                        "label": "0",
                        "generator": "real",
                        "split": "test",
                        "dataset": "unit",
                    }
                ],
            )

            rows = load_manifest(manifest_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].path, image_path.resolve())

    def test_duplicate_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            image_path = root / "sample.png"
            self._write_image(image_path)
            row = {
                "image_id": "duplicate",
                "path": "sample.png",
                "label": "1",
                "generator": "unit-generator",
                "split": "test",
                "dataset": "unit",
            }
            manifest_path = root / "manifest.csv"
            self._write_manifest(manifest_path, [row, row])

            with self.assertRaisesRegex(ValueError, "duplicate image_id"):
                load_manifest(manifest_path)

    def test_same_path_across_splits_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            image_path = root / "sample.png"
            self._write_image(image_path)
            manifest_path = root / "manifest.csv"
            rows = [
                {
                    "image_id": f"sample-{split}",
                    "path": image_path.name,
                    "label": "0",
                    "generator": "real",
                    "split": split,
                    "dataset": "unit",
                }
                for split in ("validation", "test")
            ]
            self._write_manifest(manifest_path, rows)

            with self.assertRaisesRegex(ValueError, "file path occurs across splits"):
                validate_no_cross_split_leakage(load_manifest(manifest_path))

    def test_identical_content_across_splits_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            first = root / "first.png"
            second = root / "second.png"
            self._write_image(first)
            second.write_bytes(first.read_bytes())
            manifest_path = root / "manifest.csv"
            self._write_manifest(
                manifest_path,
                [
                    {
                        "image_id": "first",
                        "path": first.name,
                        "label": "0",
                        "generator": "real",
                        "split": "validation",
                        "dataset": "unit",
                    },
                    {
                        "image_id": "second",
                        "path": second.name,
                        "label": "0",
                        "generator": "real",
                        "split": "test",
                        "dataset": "unit",
                    },
                ],
            )

            with self.assertRaisesRegex(ValueError, "byte-identical image content"):
                validate_no_cross_split_leakage(load_manifest(manifest_path))

    def test_dataset_fingerprint_changes_with_image_content(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            image_path = root / "sample.png"
            self._write_image(image_path)
            manifest_path = root / "manifest.csv"
            self._write_manifest(
                manifest_path,
                [
                    {
                        "image_id": "sample",
                        "path": image_path.name,
                        "label": "0",
                        "generator": "real",
                        "split": "test",
                        "dataset": "unit",
                    }
                ],
            )
            rows = load_manifest(manifest_path)
            original = dataset_sha256(rows, content_hashes=collect_file_hashes(rows))
            Image.new("RGB", (8, 8), color=(30, 20, 10)).save(image_path)

            self.assertNotEqual(original, dataset_sha256(rows))

    @staticmethod
    def _write_image(path: Path) -> None:
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(path)

    @staticmethod
    def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=["image_id", "path", "label", "generator", "split", "dataset"],
            )
            writer.writeheader()
            writer.writerows(rows)


class MetricTests(unittest.TestCase):
    def test_perfect_scores_produce_perfect_metrics(self) -> None:
        labels = [0, 0, 1, 1]
        scores = [0.05, 0.2, 0.8, 0.95]
        threshold = calibrate_threshold(labels, scores)
        metrics = compute_binary_metrics(labels, scores, threshold=threshold)

        self.assertEqual(threshold, 0.8)
        self.assertEqual(metrics.roc_auc, 1.0)
        self.assertEqual(metrics.average_precision, 1.0)
        self.assertEqual(metrics.balanced_accuracy, 1.0)
        self.assertEqual(metrics.f1, 1.0)
        self.assertEqual(metrics.false_positive_rate, 0.0)
        self.assertEqual(metrics.false_negative_rate, 0.0)

    def test_metrics_reject_single_class_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "both real and synthetic"):
            compute_binary_metrics([0, 0], [0.1, 0.2], threshold=0.5)


class AttackTests(unittest.TestCase):
    @staticmethod
    def synthetic_logit(image: torch.Tensor) -> torch.Tensor:
        return (image.mean(dim=(1, 2, 3)) - 0.25) * 20.0

    def test_fgsm_moves_synthetic_logit_toward_real_within_budget(self) -> None:
        clean = torch.full((2, 3, 8, 8), 0.8)
        epsilon = 8.0 / 255.0
        adversarial = generate_evasion(
            self.synthetic_logit,
            clean,
            AttackConfig(method="fgsm", epsilon=epsilon),
        )

        self.assertTrue(
            torch.all(self.synthetic_logit(adversarial) < self.synthetic_logit(clean))
        )
        self.assertTrue(torch.all(linf_distance(clean, adversarial) <= epsilon + 1e-7))
        self.assertGreaterEqual(float(adversarial.min()), 0.0)
        self.assertLessEqual(float(adversarial.max()), 1.0)

    def test_pgd_is_seeded_projected_and_clipped(self) -> None:
        clean = torch.tensor([0.001, 0.999]).view(1, 1, 1, 2).repeat(1, 3, 4, 4)
        config = AttackConfig(
            method="pgd",
            epsilon=8.0 / 255.0,
            steps=10,
            step_size=2.0 / 255.0,
            random_start=True,
            seed=123,
        )

        first = generate_evasion(self.synthetic_logit, clean, config)
        second = generate_evasion(self.synthetic_logit, clean, config)

        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.all(linf_distance(clean, first) <= config.epsilon + 1e-7))
        self.assertGreaterEqual(float(first.min()), 0.0)
        self.assertLessEqual(float(first.max()), 1.0)

    def test_zero_epsilon_returns_an_independent_clean_copy(self) -> None:
        clean = torch.rand(1, 3, 4, 4)
        adversarial = generate_evasion(
            self.synthetic_logit,
            clean,
            AttackConfig(method="pgd", epsilon=0.0, steps=10, random_start=True),
        )

        self.assertTrue(torch.equal(clean, adversarial))
        self.assertIsNot(clean, adversarial)

    def test_attack_rejects_pixels_outside_unit_range(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            generate_evasion(
                self.synthetic_logit,
                torch.full((1, 3, 4, 4), 1.1),
                AttackConfig(method="fgsm", epsilon=1.0 / 255.0),
            )


class AttackRunnerTests(unittest.TestCase):
    class MeanLogitDetector:
        name = "mean-logit-detector"
        device = torch.device("cpu")

        def image_to_tensor(self, image: Image.Image) -> torch.Tensor:
            array = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
            return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0) / 255.0

        def forward_logits(self, image_tensor: torch.Tensor) -> torch.Tensor:
            return (image_tensor.mean(dim=(1, 2, 3)) - 0.25) * 20.0

    def test_pilot_selection_uses_clean_correct_rows_per_generator(self) -> None:
        rows = [
            ManifestRow(f"a{i}", Path(f"a{i}.png"), 1, "a", "validation", "unit")
            for i in range(3)
        ] + [
            ManifestRow(f"b{i}", Path(f"b{i}.png"), 1, "b", "validation", "unit")
            for i in range(2)
        ]
        scores = {"a0": 0.9, "a1": 0.1, "a2": 0.8, "b0": 0.2, "b1": 0.3}

        selected, records = select_attack_rows(
            rows,
            scores,
            threshold=0.5,
            seed=7,
            phase="pilot",
            phase_config={
                "split": "validation",
                "clean_correct_synthetic_images_per_generator": 1,
            },
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].generator, "a")
        self.assertTrue(all(not record.selected for record in records if record.generator == "b"))

    def test_attack_runner_checks_png_budget_and_aggregates_asr(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            path = Path(directory) / "synthetic.png"
            Image.new("RGB", (8, 8), color=(204, 204, 204)).save(path)
            row = ManifestRow("synthetic:1", path, 1, "unit-generator", "validation", "unit")
            detector = self.MeanLogitDetector()
            with Image.open(path) as source:
                clean = detector.image_to_tensor(source)
            baseline_score = float(torch.sigmoid(detector.forward_logits(clean)).item())
            spec = AttackSpec(
                attack_id="fgsm_e8",
                method="fgsm",
                epsilon_255=8,
                epsilon=8.0 / 255.0,
                steps=1,
                step_size=8.0 / 255.0,
                random_start=False,
            )

            records = run_attacks(
                [row],
                detector,
                {row.image_id: baseline_score},
                threshold=0.5,
                specs=[spec],
                global_seed=9,
            )
            selections = [
                select_attack_rows(
                    [row],
                    {row.image_id: baseline_score},
                    threshold=0.5,
                    seed=9,
                    phase="pilot",
                    phase_config={
                        "split": "validation",
                        "clean_correct_synthetic_images_per_generator": 1,
                    },
                )[1][0]
            ]
            metrics = aggregate_attack_metrics(records, selections)

            self.assertEqual(len(records), 1)
            self.assertLessEqual(records[0].linf_png, 8.0 / 255.0 + 1e-7)
            self.assertEqual(metrics[0].eligible_count, 1)


class RunnerTests(unittest.TestCase):
    class MeanDetector:
        name = "mean-detector"

        def score(self, image: Image.Image) -> float:
            return float(np.asarray(image, dtype=np.float32).mean() / 255.0)

    def test_runner_calibrates_on_clean_validation_and_evaluates_test(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            rows = []
            specifications = [
                ("vr", 0, "real", "validation", 10),
                ("vf", 1, "generator-a", "validation", 240),
                ("tr", 0, "real", "test", 20),
                ("tfa", 1, "generator-a", "test", 230),
                ("tfb", 1, "generator-b", "test", 220),
            ]
            for image_id, label, generator, split, value in specifications:
                path = root / f"{image_id}.png"
                Image.new("RGB", (16, 16), color=(value, value, value)).save(path)
                rows.append(
                    {
                        "image_id": image_id,
                        "path": path.name,
                        "label": str(label),
                        "generator": generator,
                        "split": split,
                        "dataset": "unit",
                    }
                )

            manifest_path = root / "manifest.csv"
            ManifestTests._write_manifest(manifest_path, rows)
            manifest = load_manifest(manifest_path)
            scores = score_manifest(
                manifest,
                self.MeanDetector(),
                [{"name": "clean"}, {"name": "jpeg", "quality": 90}],
            )
            self.assertTrue(
                all(score.original_width == 16 and score.original_height == 16 for score in scores)
            )
            self.assertTrue(
                all(score.source_width == 16 and score.source_height == 16 for score in scores)
            )
            threshold, results = evaluate_scores(scores)

            self.assertGreater(threshold, 0.5)
            self.assertEqual(len(results), 8)
            self.assertTrue(all(result.metrics.roc_auc == 1.0 for result in results))
            self.assertTrue(any(result.generator == "macro" for result in results))
            self.assertTrue(
                all(result.metrics.count == 3 for result in results if result.generator == "macro")
            )
            self.assertTrue(
                all(
                    result.roc_auc_degradation == 0.0
                    for result in results
                    if result.condition == "clean"
                )
            )

    def test_runner_rejects_duplicate_condition_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate condition"):
            score_manifest([], self.MeanDetector(), [{"name": "clean"}, {"name": "clean"}])

    def test_runner_applies_source_preprocess_before_conditions(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            path = root / "wide.png"
            Image.new("RGB", (20, 10), color=(128, 128, 128)).save(path)
            manifest_path = root / "manifest.csv"
            ManifestTests._write_manifest(
                manifest_path,
                [
                    {
                        "image_id": "wide",
                        "path": path.name,
                        "label": "0",
                        "generator": "real",
                        "split": "validation",
                        "dataset": "unit",
                    }
                ],
            )

            records = score_manifest(
                load_manifest(manifest_path),
                self.MeanDetector(),
                [{"name": "clean"}],
                source_preprocess={
                    "name": "center_square_resize",
                    "size": 8,
                    "interpolation": "bicubic",
                },
            )

            self.assertEqual(records[0].original_width, 20)
            self.assertEqual(records[0].original_height, 10)
            self.assertEqual(records[0].source_width, 8)
            self.assertEqual(records[0].source_height, 8)


class CNNDetectionAdapterTests(unittest.TestCase):
    def test_adapter_loads_checkpoint_and_scores_rgb_image(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            model = resnet50(weights=None, num_classes=1)
            build_compatible_checkpoint(checkpoint, model)

            adapter = CNNDetectionAdapter(checkpoint, device="cpu")
            score = adapter.score(Image.new("RGB", (64, 64), color=(128, 64, 32)))

            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_forward_logits_keeps_gradient_for_future_attacks(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            model = resnet50(weights=None, num_classes=1)
            build_compatible_checkpoint(checkpoint, model)
            adapter = CNNDetectionAdapter(checkpoint, device="cpu")
            image = torch.full((1, 3, 64, 64), 0.5, requires_grad=True)

            adapter.forward_logits(image).sum().backward()

            self.assertIsNotNone(image.grad)
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertTrue(all(parameter.grad is None for parameter in adapter.model.parameters()))

    def test_amp_requires_cuda(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            checkpoint = Path(directory) / "checkpoint.pth"
            model = resnet50(weights=None, num_classes=1)
            build_compatible_checkpoint(checkpoint, model)

            with self.assertRaisesRegex(ValueError, "requires a CUDA device"):
                CNNDetectionAdapter(checkpoint, device="cpu", use_amp=True)


class UniversalFakeDetectAdapterTests(unittest.TestCase):
    class TinyVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.last_shape: tuple[int, ...] | None = None

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            self.last_shape = tuple(image.shape)
            pooled = image.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
            return pooled.repeat(1, 768)

    class TinyClip(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = UniversalFakeDetectAdapterTests.TinyVisual()

    def test_adapter_uses_official_center_crop_and_scores(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            checkpoint = root / "head.pth"
            backbone = root / "clip.pt"
            backbone.touch()
            torch.save(torch.nn.Linear(768, 1).state_dict(), checkpoint)
            tiny_clip = self.TinyClip()

            with patch(
                "aigid_robustness.adapters.universalfakedetect.clip.load",
                return_value=(tiny_clip, None),
            ):
                adapter = UniversalFakeDetectAdapter(checkpoint, backbone, device="cpu")
            score = adapter.score(Image.new("RGB", (400, 300), color=(128, 64, 32)))

            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertEqual(adapter.visual.last_shape, (1, 3, 224, 224))

    def test_forward_logits_keeps_gradient_for_future_attacks(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            root = Path(directory)
            checkpoint = root / "head.pth"
            backbone = root / "clip.pt"
            backbone.touch()
            torch.save(torch.nn.Linear(768, 1).state_dict(), checkpoint)

            with patch(
                "aigid_robustness.adapters.universalfakedetect.clip.load",
                return_value=(self.TinyClip(), None),
            ):
                adapter = UniversalFakeDetectAdapter(checkpoint, backbone, device="cpu")
            image = torch.full((1, 3, 256, 256), 0.5, requires_grad=True)

            adapter.forward_logits(image).sum().backward()

            self.assertIsNotNone(image.grad)
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertTrue(all(parameter.grad is None for parameter in adapter.visual.parameters()))
            self.assertTrue(all(parameter.grad is None for parameter in adapter.head.parameters()))


class CommunityForensicsAdapterTests(unittest.TestCase):
    class TinyViT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Linear(384, 1)
            self.last_shape: tuple[int, ...] | None = None

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            self.last_shape = tuple(image.shape)
            pooled = image.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1)
            return self.head(pooled.repeat(1, 384))

    def _write_checkpoint(self, path: Path, model: torch.nn.Module) -> None:
        save_file({f"vit.{key}": value for key, value in model.state_dict().items()}, str(path))

    def test_adapter_uses_official_resize_crop_and_scores(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            checkpoint = Path(directory) / "model.safetensors"
            source_model = self.TinyViT()
            self._write_checkpoint(checkpoint, source_model)
            loaded_model = self.TinyViT()

            with patch(
                "aigid_robustness.adapters.community_forensics.timm.create_model",
                return_value=loaded_model,
            ):
                adapter = CommunityForensicsAdapter(checkpoint, device="cpu")
            score = adapter.score(Image.new("RGB", (400, 300), color=(128, 64, 32)))

            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            self.assertEqual(adapter.model.last_shape, (1, 3, 224, 224))

    def test_forward_logits_keeps_gradient_for_future_attacks(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_ROOT) as directory:
            checkpoint = Path(directory) / "model.safetensors"
            source_model = self.TinyViT()
            self._write_checkpoint(checkpoint, source_model)

            with patch(
                "aigid_robustness.adapters.community_forensics.timm.create_model",
                return_value=self.TinyViT(),
            ):
                adapter = CommunityForensicsAdapter(checkpoint, device="cpu")
            image = torch.full((1, 3, 300, 400), 0.5, requires_grad=True)

            adapter.forward_logits(image).sum().backward()

            self.assertIsNotNone(image.grad)
            self.assertTrue(torch.isfinite(image.grad).all())
            self.assertTrue(all(parameter.grad is None for parameter in adapter.model.parameters()))


if __name__ == "__main__":
    unittest.main()
