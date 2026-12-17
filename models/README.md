# Model checkpoints

Model weights are stored under `models/weights/` and are intentionally excluded
from version control.

## CNNDetection

- Upstream project: <https://github.com/PeterWang512/CNNDetection>
- Checkpoint: `blur_jpg_prob0.5.pth`
- Training augmentation: Blur+JPEG with probability 0.5
- Upstream license: CC BY-NC-SA 4.0
- Official download declaration:
  `weights/download_weights.sh` in the upstream repository
- Local downloader: `scripts/download_cnndetection_weights.py`

Verified on 2026-10-21:

- Size: `282442597` bytes
- SHA-256: `3533f3e58a3b82215f21197f2faf4e99b911ec42a4a6e2d7823e04d5f3fd245a`

## UniversalFakeDetect

- Upstream project: <https://github.com/WisconsinAIVision/UniversalFakeDetect>
- Detector: frozen OpenAI CLIP ViT-L/14 visual encoder plus the released linear
  probe `fc_weights.pth`
- Upstream code license: MIT
- Local downloader: `scripts/download_universalfakedetect_weights.py`

Verified on 2026-10-21:

- Linear head: `4083` bytes, SHA-256
  `477100745713bcc957beb2b40859536859b6483fd6301b3b9293151b194c7847`
- CLIP ViT-L/14: `932768134` bytes, SHA-256
  `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836`

## Community Forensics 224

- Upstream project: <https://github.com/JeongsooP/Community-Forensics>
- Official model: <https://huggingface.co/OwensLab/commfor-model-224>
- Detector: end-to-end ViT-Small/16 trained on diverse community generators
- Evaluation transform: resize the short side to 256, center-crop 224, then
  apply ImageNet mean/std normalization
- Upstream code and model license: MIT
- Local downloader: `scripts/download_community_forensics_weights.py`

Expected SHA-256:

- `model.safetensors`: `86678644` bytes,
  `a6cc439d5a6d2dfadd60c77d27a2838ad55b34e601ecd30f46ad97266d6ac4e0`
