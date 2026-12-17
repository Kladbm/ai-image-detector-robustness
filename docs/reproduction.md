# AIGI Robustness Benchmark

Reproducible experimental stand for a master's thesis on the robustness of
AI-generated image detectors under post-processing and evasion attacks.

The project is intentionally split into two layers:

1. A model-independent benchmark core that owns manifests, deterministic image
   transformations, metrics, and result files.
2. Isolated adapters for third-party detectors. Each adapter returns one raw
   score per image and keeps the detector's original preprocessing intact.

Large datasets, model weights, and generated outputs are not committed to the
repository.

## Experiment definition

- Primary task: binary classification, `real` versus `synthetic`.
- Primary dataset: Synthbuster fake images paired with RAISE-1k real images.
- Detectors: Community Forensics 224, UniversalFakeDetect, and CNNDetection.
- Corruptions: JPEG, Gaussian blur, downscaling, crop, and fixed combined
  processing chains.
- Metrics: ROC-AUC, average precision, balanced accuracy, F1, false-positive
  and false-negative rates, TPR at fixed FPR, and degradation from the clean
  baseline.

## Repository layout

```text
configs/                 experiment definitions
data/manifests/          tracked CSV manifests only
src/aigid_robustness/    benchmark implementation
tests/                   deterministic unit tests
models/weights/          downloaded checkpoints (ignored)
outputs/                 scores, tables, and plots (ignored)
```

## Manifest contract

Every input image is described by a CSV row with these columns:

```text
image_id,path,label,generator,split,dataset
```

- `image_id` must be unique and stable.
- `path` may be absolute or relative to a supplied data root.
- `label` is `0` for real and `1` for synthetic.
- `generator` is `real` for authentic images or the generator name for fakes.
- `split` is one of `train`, `validation`, or `test`.
- `dataset` records the source benchmark.

Splits are defined before transformations. Every transformed version retains
the original `image_id`. A normal run also rejects paths and byte-identical
image content repeated across validation and test splits.

## Environment

The detector environment uses a project-local Python 3.11 virtual environment.
On Windows with an NVIDIA GPU, install an official CUDA build of PyTorch first,
then install the project dependencies:

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e ".[analysis,dev]"
```

## Current smoke check

The initial implementation validates manifests, applies deterministic
transformations, and extracts classical features inspired by the previous
PixelProfile work:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The CNNDetection adapter, its official checkpoint source, common scoring runner,
and metric calculation are now included. Download the official checkpoint with:

```powershell
.venv\Scripts\python.exe scripts\download_cnndetection_weights.py
```

Prepare the two upstream images used only for an engineering smoke test:

```powershell
.venv\Scripts\python.exe scripts\prepare_cnndetection_official_smoke.py
```

Run an experiment with:

```powershell
.venv\Scripts\python.exe -m aigid_robustness run `
  --detector cnndetection `
  --checkpoint models\weights\cnndetection\blur_jpg_prob0.5.pth `
  --manifest data\manifests\cnndetection_official_smoke.csv `
  --protocol configs\smoke_protocol.json `
  --output-dir outputs\cnndetection-smoke `
  --allow-smoke-leakage
```

The runner writes raw scores, aggregated metrics, and metadata with SHA-256
fingerprints for the manifest, complete image dataset, protocol, and checkpoint.
The explicit leakage override is permitted only because this two-image run is a
technical pipeline check; its metrics are not thesis evidence. Normal dataset
runs fail if source paths or byte-identical images occur across splits.

## Full benchmark data

The first scientific baseline uses the official Synthbuster archive together
with its matching RAISE-1k real-image archive. Expected sizes, published MD5
checksums, licensing notes, and safe extraction instructions are recorded in
`../data/README.md`.

Content inspection is mandatory rather than trusting filename extensions.
The released Firefly files are JPEG bitstreams named `.png`; the primary clean
manifest therefore uses the eight genuine-PNG synthetic groups plus RAISE-1k.
Firefly is reserved for a separately reported compression-bias control. The
manifest builder also links byte-identical content under different stems so it
cannot cross the validation/test boundary.

After extraction and manifest generation, the clean baseline uses
`configs/clean_baseline.json`. It is intentionally separate from the
13-condition robustness protocol so that data integrity, class composition,
split isolation, and detector output can be audited before the expensive full
matrix in `configs/robustness_protocol.json` is launched. On a supported NVIDIA
GPU, `--amp` enables recorded CUDA
float16 autocast to reduce runtime and peak memory without changing the stored
checkpoint.

```powershell
.venv\Scripts\python.exe scripts\verify_and_extract_synthbuster.py
.venv\Scripts\python.exe scripts\build_synthbuster_manifest.py
.venv\Scripts\python.exe -m aigid_robustness run `
  --detector cnndetection `
  --checkpoint models\weights\cnndetection\blur_jpg_prob0.5.pth `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\clean_baseline.json `
  --output-dir outputs\cnndetection-synthbuster-clean `
  --amp
```

Before accepting an AMP baseline, compare its continuous scores with an FP32
audit subset. On the current RTX 3050 setup, the 45-image scientific audit had
no test decision disagreements but changed aggregate ROC-AUC from 0.5417 to
0.5972 and changed at least one per-generator ROC-AUC by 0.2222. AMP is
therefore rejected for reported CNNDetection results; use FP32 despite its
higher memory and runtime cost.

## UniversalFakeDetect

Install the detector extra, then download and verify the official linear head
and OpenAI CLIP ViT-L/14 backbone:

```powershell
$env:UV_CACHE_DIR=(Resolve-Path '.uv-cache').Path
uv pip install --python .\.venv\Scripts\python.exe -e ".[detectors]"
.venv\Scripts\python.exe scripts\download_universalfakedetect_weights.py
```

Run the same clean manifest and threshold-calibration protocol in FP32:

```powershell
.venv\Scripts\python.exe -m aigid_robustness run `
  --detector universalfakedetect `
  --checkpoint models\weights\universalfakedetect\fc_weights.pth `
  --backbone-checkpoint models\weights\clip\ViT-L-14.pt `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\clean_baseline.json `
  --output-dir outputs\universalfakedetect-synthbuster-clean-fp32
```

The adapter follows the released evaluation code rather than CLIP's generic
inference transform: center-crop to 224 pixels without a preceding resize,
convert to tensor, and apply CLIP mean/std normalization.

## Community Forensics 224

Install the detector dependencies and download the verified official local
checkpoint:

```powershell
$env:UV_CACHE_DIR=(Resolve-Path '.uv-cache').Path
uv pip install --python .\.venv\Scripts\python.exe -e ".[detectors]"
.venv\Scripts\python.exe scripts\download_community_forensics_weights.py
```

The adapter reproduces the official deterministic test transform: resize the
short side to 256 pixels, center-crop to 224 pixels, convert to `[0, 1]`, and
apply ImageNet mean/std normalization. A later scientific run uses the same
manifest and threshold protocol as the other detectors:

```powershell
.venv\Scripts\python.exe -m aigid_robustness run `
  --detector community_forensics `
  --checkpoint models\weights\community_forensics_224\model.safetensors `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\clean_baseline.json `
  --output-dir outputs\community-forensics-224-synthbuster-clean-fp32
```

The clean baseline and the later 13-condition robustness experiment use
separate output directories so that their provenance remains independently
auditable.

## Post-processing robustness matrix

The fixed robustness protocol contains the clean condition plus twelve JPEG,
blur, downscale, crop, and combined-processing conditions. The classification
threshold is calibrated once on clean validation data and is not retuned after
processing. Run the three detectors with the same manifest and protocol:

```powershell
.venv\Scripts\python.exe -m aigid_robustness run `
  --detector cnndetection `
  --checkpoint models\weights\cnndetection\blur_jpg_prob0.5.pth `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\robustness_protocol.json `
  --output-dir outputs\cnndetection-synthbuster-robustness-fp32 `
  --progress-every 100

.venv\Scripts\python.exe -m aigid_robustness run `
  --detector universalfakedetect `
  --checkpoint models\weights\universalfakedetect\fc_weights.pth `
  --backbone-checkpoint models\weights\clip\ViT-L-14.pt `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\robustness_protocol.json `
  --output-dir outputs\universalfakedetect-synthbuster-robustness-amp `
  --progress-every 100 `
  --amp

.venv\Scripts\python.exe -m aigid_robustness run `
  --detector community_forensics `
  --checkpoint models\weights\community_forensics_224\model.safetensors `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --protocol configs\robustness_protocol.json `
  --output-dir outputs\community-forensics-224-synthbuster-robustness-fp32 `
  --progress-every 100
```

UniversalFakeDetect uses AMP only after a paired FP32/AMP audit across all 13
conditions found no test-decision disagreements and no material ROC-AUC
difference. CNNDetection failed the corresponding ranking-stability audit and
therefore remains in FP32. Community Forensics is also reported in FP32.

After all three runs are complete, build the validated macro comparison:

```powershell
.venv\Scripts\python.exe scripts\compare_robustness_detectors.py `
  outputs\cnndetection-synthbuster-robustness-fp32\metrics.csv `
  outputs\universalfakedetect-synthbuster-robustness-amp\metrics.csv `
  outputs\community-forensics-224-synthbuster-robustness-fp32\metrics.csv `
  --markdown outputs\robustness-comparison.md `
  --figure outputs\robustness-comparison.png
```

## Final white-box adversarial evaluation

The fixed protocol in `configs/adversarial_attack_protocol.json` defines a
targeted synthetic-to-real evasion task in source RGB `[0, 1]` space. Final
evaluation uses the same deterministic 800-image test selection for every
detector. ASR is calculated only on the source model's clean-correct subset and
is reported after a lossless 8-bit PNG roundtrip.

FGSM is run once per model for `epsilon_255=0,1,2,4,8`. PGD-20 is deliberately
split into one output directory per non-zero epsilon so a completed budget is
an independently auditable result. The exact model commands follow the same
`aigid_robustness attack` contract shown by:

```powershell
.venv\Scripts\python.exe -m aigid_robustness attack `
  --detector universalfakedetect `
  --checkpoint models\weights\universalfakedetect\fc_weights.pth `
  --backbone-checkpoint models\weights\clip\ViT-L-14.pt `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --baseline-dir outputs\universalfakedetect-synthbuster-clean-fp32 `
  --protocol configs\adversarial_attack_protocol.json `
  --output-dir outputs\universalfakedetect-adversarial-final-pgd-e1 `
  --phase final --device cuda --method pgd --epsilon-255 1
```

After all 15 directories are complete, validate them and regenerate the final
tables and figure:

```powershell
.venv\Scripts\python.exe scripts\compare_adversarial_final.py
```

This command refuses inconsistent selections, eligible subsets, attack IDs,
row counts, or incomplete metadata. It writes:

- `outputs/adversarial-final-overall.csv`;
- `outputs/adversarial-final-by-generator.csv`;
- `outputs/adversarial-final-comparison.md`;
- `outputs/adversarial-final-asr.png`.

## Transfer evaluation

The transfer stage uses `configs/transfer_attack_protocol_v2.json`. The original
white-box PNG bytes were not retained and CUDA backward did not reproduce every
old PNG bit-for-bit, so transfer artifacts form a new, explicitly recorded
lineage. Every artifact must preserve the saved source decision, satisfy the
pixel budget, receive a new SHA-256, and pass a diagonal source=target control.

Generate one source cache, then score the fixed bytes with each target model:

```powershell
.venv\Scripts\python.exe -m aigid_robustness transfer-generate `
  --detector cnndetection `
  --checkpoint models\weights\cnndetection\blur_jpg_prob0.5.pth `
  --manifest data\manifests\synthbuster_raise1k.csv `
  --whitebox-dir outputs\cnndetection-adversarial-final-fgsm-e0-e8 `
  --protocol configs\transfer_attack_protocol_v2.json `
  --output-dir outputs\transfer-artifacts-cnndetection-fgsm-e1 `
  --device cuda --attack-id fgsm_e1

.venv\Scripts\python.exe -m aigid_robustness transfer-score `
  --detector universalfakedetect `
  --checkpoint models\weights\universalfakedetect\fc_weights.pth `
  --backbone-checkpoint models\weights\clip\ViT-L-14.pt `
  --target-baseline-dir outputs\universalfakedetect-synthbuster-clean-fp32 `
  --artifact-dir outputs\transfer-artifacts-cnndetection-fgsm-e1 `
  --protocol configs\transfer_attack_protocol_v2.json `
  --output-dir outputs\transfer-cnndetection-to-universalfakedetect-fgsm-e1 `
  --device cuda
```

After every source-target pair for an attack is complete, validate and build the
matrices:

```powershell
.venv\Scripts\python.exe scripts\compare_transfer_runs.py
```

The resumable matrix orchestrator runs all three source models against all three
targets. For the completed PGD experiment:

```powershell
.venv\Scripts\python.exe scripts\run_transfer_matrix.py `
  --method pgd --epsilon-255 1 --epsilon-255 2 `
  --epsilon-255 4 --epsilon-255 8 --device cuda --progress-every 100
```

The comparison script validates 72 FGSM/PGD source-target-attack combinations
and writes `outputs/transfer-overall.csv`, `outputs/transfer-by-generator.csv`,
`outputs/transfer-comparison.md`, and `outputs/transfer-matrix.png`.

## Stratified analysis and visual examples

The final analysis is regenerated from the saved clean, robustness, white-box,
and transfer scores; it does not run detector inference again:

```powershell
.venv\Scripts\python.exe scripts\analyze_stratified_results.py
.venv\Scripts\python.exe scripts\build_attack_examples.py
```

The first command validates all expected run counts and joins, then writes
generator tables, resolution-band tables, a within-generator Spearman control,
and two summary figures:

- `outputs/stratified-analysis.md`;
- `outputs/stratified-clean-resolution.csv`;
- `outputs/stratified-whitebox-resolution.csv`;
- `outputs/stratified-transfer-resolution.csv`;
- `outputs/stratified-within-generator.csv`;
- `outputs/stratified-generator.png`;
- `outputs/stratified-resolution.png`.

The second command validates all 9744 transfer-v2 PNG artifacts and produces a
deterministic selection registry plus three panels for representative
white-box successes, white-box failures, and a same-PNG transfer contrast:

- `outputs/attack-example-selection.csv`;
- `outputs/attack-examples-whitebox-success.png`;
- `outputs/attack-examples-whitebox-failure.png`;
- `outputs/attack-examples-transfer-contrast.png`.

## Supplementary validation

The corrective validation stage adds paired stratified bootstrap confidence
intervals, symmetric 256/512-pixel geometry controls, a score-blind geometry
matching support audit, and an in-domain ProGAN sanity check. The frozen
protocol, input/output directories, seeds, checksums, and interpretation rules
are recorded in `supplementary_validation_protocol_uk.md`.

Regenerate the analyses from completed score files with:

```powershell
.venv\Scripts\python.exe scripts\analyze_bootstrap_auc.py
.venv\Scripts\python.exe scripts\compare_resolution_controls.py
.venv\Scripts\python.exe scripts\audit_geometry_matching_support.py
.venv\Scripts\python.exe scripts\analyze_progan_sanity.py
```

The official ProGAN archive is verified before extraction, and only the
deterministically selected 2000-image sanity subset is extracted. Its source,
expected SHA-256, license note, and preparation command are documented in
`../data/README.md`.


