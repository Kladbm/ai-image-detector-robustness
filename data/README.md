# Research data

Large archives and extracted images are intentionally ignored by Git.

## Synthbuster benchmark

- Synthetic source: Synthbuster, Zenodo record `10066460`.
- Real source: the matching RAISE-1k archive distributed by the University of
  Naples GRIP group from the official RAISE source.
- Intended use: research/non-commercial evaluation; preserve and review the
  upstream terms before redistributing any files.

Expected archives in `data/raw/archives/`:

| File | Bytes | MD5 |
| --- | ---: | --- |
| `synthbuster.zip` | 12,372,557,226 | `0695bd328e16ea21c5c9cc2ae1d994ff` |
| `real_RAISE_1k.zip` | 1,646,333,296 | `a6aad7728226218f22a28b9c9aacaa2c` |

Resume-capable Windows download commands:

```powershell
New-Item -ItemType Directory -Force data\raw\archives | Out-Null
curl.exe -L --fail --retry 5 --retry-delay 10 -C - `
  -o data\raw\archives\synthbuster.zip `
  "https://zenodo.org/records/10066460/files/synthbuster.zip?download=1"
curl.exe -L --fail --retry 5 --retry-delay 10 -C - `
  -o data\raw\archives\real_RAISE_1k.zip `
  "https://www.grip.unina.it/download/prog/DMimageDetection/real_RAISE_1k.zip"
```

The checksums are those published with the download script used by the
open-source ClipBased Synthetic Image Detection project. Verify and extract the
archives with:

```powershell
.venv\Scripts\python.exe scripts\verify_and_extract_synthbuster.py
```

The script validates exact sizes and checksums, rejects path traversal, and
does not silently replace an extracted file whose size differs.

## Content-format audit

The archive uses `.png` names for every generator, but the filename extension
is not sufficient evidence of lossless storage. Pillow inspection of the
decoded container found:

- RAISE-1k and eight synthetic groups: 1,000 genuine PNG bitstreams each;
- Firefly: 1,000 JPEG/JFIF bitstreams stored under `.png` filenames.

The primary clean benchmark therefore excludes Firefly. This preserves the
requirement that both classes begin from lossless PNG containers without a
known preceding JPEG encoding. Firefly remains available for a separately
labelled compression-bias control and must not be merged into the primary
clean results.

`build_synthbuster_manifest.py` enforces the container check, selects the
eight lossless synthetic groups by default, and keeps byte-identical content
under different stems in the same split. The resulting full manifest has
9,000 records: 200 paired prompts per group for validation and 800 for test.

## Official ProGAN in-domain sanity set

The separate official `progan_testset.zip` is distributed in the
`sywang/CNNDetection` Hugging Face dataset at revision
`2dd6d95d4333188b8616f3d34970ea800ca1e339`. The file is approximately 834 MB,
uses the upstream CC BY-NC-SA 4.0 dataset license, and has SHA-256:

`206c39e2b12395680c50cc631cfeecc6ca51db0cb1ac543b0a9558e4a11e7d8b`

The local preparation script verifies that digest and safely selects 50 real
and 50 fake images from each of 20 categories without using detector scores.
Within every category and class, 10 images are assigned to validation and 40
to test by a SHA-256 rank with seed `20261023`. This produces 400 validation
and 1,600 test records while avoiding extraction of unused images.

```powershell
curl.exe -L --fail --retry 5 --retry-delay 5 -C - `
  -o data\raw\forensynths\progan_testset.zip `
  "https://huggingface.co/datasets/sywang/CNNDetection/resolve/2dd6d95d4333188b8616f3d34970ea800ca1e339/progan_testset.zip?download=true"
.venv\Scripts\python.exe scripts\prepare_forensynths_progan_sanity.py
```
