# AI-Generated Image Detector Robustness Benchmark

**Computer vision · Machine learning evaluation · AI security**

A reproducible research project completed for a master's degree in cybersecurity at
V. N. Karazin Kharkiv National University (December 2026).

I developed a model-independent evaluation pipeline to measure how reliably three
pretrained detectors distinguish authentic photographs from fully AI-generated
images when inputs undergo ordinary image processing and controlled robustness tests.

![Clean benchmark and controlled post-processing comparison](assets/benchmark-results.png)

## What I built

- Python/PyTorch benchmark with isolated adapters for CNNDetection, UniversalFakeDetect
  and Community Forensics 224.
- Deterministic data manifests, content-based duplicate checks, validation-only
  threshold calibration, and consistent image transformations across both classes.
- ROC-AUC, average precision, balanced accuracy and F1 reporting, with results
  stratified by generator and source resolution.
- Paired bootstrap confidence intervals, precision audits, geometry controls and
  validation on a separate in-domain dataset.
- Structured CSV results and SHA-256 provenance metadata for reproducible analysis.

## Results

The primary dataset contains **9,000 images** (1,000 RAISE-1k photographs and
8,000 Synthbuster images from eight generators). Across the three detectors,
the robustness matrix produced 351,000 individual scores over 13 conditions.

| Detector | Clean FP32 macro ROC-AUC | 95% bootstrap CI |
|---|---:|---:|
| CNNDetection | 0.4111 | 0.3912–0.4306 |
| UniversalFakeDetect | 0.7740 | 0.7591–0.7883 |
| Community Forensics 224 | **0.9025** | 0.8936–0.9113 |

Community Forensics performed best on the clean dataset, but its robustness score
fell to 0.5727 under combined processing. UniversalFakeDetect was particularly
sensitive to blur, and the detector ranking depended on the generator. The
in-domain ProGAN controls show why a strong result on one distribution does not
guarantee generalization.

The technical takeaway is to evaluate detectors on realistic input conditions,
monitor distribution shifts, and communicate uncertainty before relying on
predictions or deploying automated decisions.

## Repository

| Path | Contents |
|---|---|
| [src/aigid_robustness](src/aigid_robustness) | Benchmark, preprocessing, adapters and evaluation metrics |
| [configs](configs) | Versioned experiment protocols |
| [scripts](scripts) | Data preparation and analysis utilities |
| [tests](tests) | Automated checks |
| [outputs](outputs) | Aggregate research results and provenance metadata |
| [docs/reproduction.md](docs/reproduction.md) | Detailed reproduction instructions |
| [data](data) / [models](models) | Upstream dataset and checkpoint documentation |

## Getting started

Python 3.11 was used for the experiments. Install the appropriate official PyTorch
and torchvision build for your platform, then install the project:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -e ".[analysis,detectors,dev]"
python -m unittest discover -s tests -v
```

For model-specific dependencies and benchmark data, see the
[reproduction guide](docs/reproduction.md). Model weights and source images must be
obtained directly from their upstream providers under their respective terms.

## Limitations

The evaluation covers the selected detectors, generators, and datasets.
It is not a universal estimate of real-world detector performance. The source
datasets differ in resolution, content and provenance. Results also depend on
the chosen preprocessing and threshold calibration protocol. Controlled resizing
helps characterize these effects but does not eliminate all confounding factors.

## Author

Kyrylo Velychko — master's research project, 2026.

Third-party model and dataset credit, sources, and license details are documented
in [models/README.md](models/README.md) and [data/README.md](data/README.md).
