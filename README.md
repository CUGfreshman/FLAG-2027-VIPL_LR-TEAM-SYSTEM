# HAPE

**Hybrid Alignment of Pretrained Encoders for Face–Voice Association Across Languages and Gender**

<p align="center">
  <a href="https://github.com/CUGfreshman/FLAG-2027-VIPL_LR-TEAM-SYSTEM"><img src="https://img.shields.io/badge/Code-HAPE-blue.svg" alt="Code"></a>
  <img src="https://img.shields.io/badge/Task-Face--Voice%20Association-green.svg" alt="Task">
</p>

<p align="center">
  <strong>English</strong> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/readme/framework.png" width="95%" alt="HAPE framework">
</p>

## Overview

**HAPE** addresses the two requirements of the FLAG 2027 challenge: maintaining performance on languages unseen during training, without relying on gender cues. Publicly available pretrained encoders provide reusable representations. HAPE keeps these encoders frozen and learns only the cross-modal mapping between faces and voices, combining two ways of obtaining this mapping: training embedding heads, and solving canonical correlation analysis (CCA) projections in closed form.

### Embedding-Head Branch

- On top of the frozen PE-AV, FaceNet and WeSpeaker features, this branch trains only two lightweight embedding heads, which map the face and audio features into a shared embedding space.
- It is trained with a bidirectional cross-modal contrastive loss. With a face or an audio clip as the anchor, the loss pulls the other modality of the same speaker closer and pushes away negatives of different identities from the same dataset, so that the two modalities are aligned in the shared space.

### CCA Branches

- The five CCA branches use different encoder combinations and align face and audio features in a shared space through CCA.
- The alignment is built on identity prototypes: each training identity is represented by the mean of its features, and the CCA projections are solved in closed form from the weighted covariance of the prototypes. This requires no backpropagation, so identities from the external VoxCeleb2 dataset can be added directly to the competition data.

### Gender-Direction Removal and Fusion

- For the same-gender evaluation, HAPE uses iterative nullspace projection (INLP) to remove gender directions from the embeddings of each branch, which reduces the reliance on gender differences.
- Each branch computes its own face–voice distance, and the final score is the equal-weight average of these distances. English and Bangla use the same branches and weights.

## Main Results

The table compares HAPE with the official FOP baseline in terms of equal error rate (EER, %, lower is better) in the evaluation phase of FLAG 2027. `no_gender` is the evaluation without the gender constraint and `gender` is the same-gender evaluation; English is the heard language and Bangla is the unheard language. HAPE achieves an average EER of 16.25% and ranks fourth.

| System | English no_gender | Bangla no_gender | English gender | Bangla gender | Avg. EER |
|---|---:|---:|---:|---:|---:|
| FOP | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |
| **HAPE** | **12.24** | **13.72** | **15.87** | **23.18** | **16.25** |

## Quick Start

This repository supports two ways of use: running inference with the released checkpoints (Sections 1 to 3), or retraining and refitting (Sections 1, 2 and 4).

### 1. Environment Setup

You need Linux or WSL, Python 3.12, and FFmpeg and FFprobe for decoding video and audio. Clone the repository and install the dependencies:

```bash
git clone https://github.com/CUGfreshman/FLAG-2027-VIPL_LR-TEAM-SYSTEM.git
cd FLAG-2027-VIPL_LR-TEAM-SYSTEM

python3.12 -m venv .venv
source .venv/bin/activate

# Install PyTorch built for CUDA 12.8
python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-encoders.txt -e .
```

CUDA is required for feature extraction and training. Keep the whole repository: `scripts/`, `configs/`, `checkpoints/` and `vendor/` are not included in the installed package.

<details>
<summary>Scoring already-extracted features on CPU only</summary>

Replace the two `pip install` commands above with:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
```

</details>

### 2. Download Pretrained Weights and Data

The seven learned parameter files of HAPE are included in the repository under `checkpoints/` and can be verified with `checkpoints/SHA256SUMS`, so there is nothing to download for them. What you need to download are the frozen pretrained encoders and, for retraining, the data.

#### 2.1 Pretrained Encoders

One command downloads all encoder weights (about 12 GB) to `weights/` and clones the ImageBind and InsightFace sources to `external/`:

```bash
python scripts/download_weights.py
```

Files that are already downloaded are skipped, and an interrupted download resumes when you run the command again. To download only some of the encoders, use `--only`, for example `--only peav facenet`.

<details>
<summary>Manual download</summary>

| Encoder | Download link | Location | Size |
|---|---|---|---|
| PE-AV Base | [facebook/pe-av-base](https://huggingface.co/facebook/pe-av-base/tree/1c4c329b78d80a18d860ebfb05daebff4bc44518), revision `1c4c329b78d80a18d860ebfb05daebff4bc44518`; download all files except `README.md` | `weights/pe-av-base/` | 4.1 GB |
| FaceNet | [VGGFace2 weights](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt) | `weights/facenet/20180402-114759-vggface2.pt` | 112 MB |
| WeSpeaker | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), revision `f0c48c298fd835726c27956a5d617bad7115627e`; only `avg_model` is needed | `weights/wespeaker/avg_model` | 45 MB |
| ImageBind | [imagebind_huge.pth](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth) | `weights/imagebind/imagebind_huge.pth` | 4.8 GB |
| ArcFace | [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip); after extraction only `det_10g.onnx` and `w600k_r50.onnx` are needed | `weights/arcface/buffalo_l/` | 289 MB |
| DINOv2 Large | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c), revision `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`; only `model.safetensors`, `config.json` and `preprocessor_config.json` are needed | `weights/dinov2-large/` | 1.2 GB |
| Whisper Large v3 | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1), revision `06f233fe06e710322aca913c1bc4249a0d71fce1`; only the encoder is needed, extracted with the script below | `weights/whisper-large-v3-encoder/` | about 1.3 GB |

The Whisper encoder and the ImageBind and InsightFace sources are obtained with the following commands:

```bash
python scripts/download_whisper_encoder.py --output weights/whisper-large-v3-encoder

mkdir -p external
git clone https://github.com/facebookresearch/ImageBind.git external/imagebind
git -C external/imagebind checkout --detach 53680b02d7e37b19b124fa37bae4b6c98c38f5be
git clone https://github.com/deepinsight/insightface.git external/insightface
git -C external/insightface checkout --detach c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52
```

`configs/encoders.example.json` already points to the locations above and does not need to be modified. The adapters load the sources directly from `external/`; do not install them as Python packages.

</details>

#### 2.2 Data

**Inference only:** no training data is needed. List the face images and audio clips you want to compare in a CSV file; the format is described in 3.2. To run on the FLAG 2027 evaluation data, which is provided by the organizers, see the official [FLAG_2027 repository](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset).

**Retraining:** the following three datasets are needed.

| Data | Purpose | Download | Location |
|---|---|---|---|
| MAV-Celeb V1, V2 | English training | [mavceleb/mavceleb_baseline](https://github.com/mavceleb/mavceleb_baseline) | `data/MAV-Celeb/v1/`, `data/MAV-Celeb/v2/` |
| MAV-Celeb V4 | Official training set | [FLAG_2027 repository](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset) | `data/MAV-Celeb/V4/` |
| VoxCeleb2 development set | CCA fitting | [Reverb/voxceleb2](https://huggingface.co/datasets/Reverb/voxceleb2) mirror; download the nine parts `vox2_dev_mp4_partaa` to `vox2_dev_mp4_partai`, about 267 GB | `data/VoxCeleb2/` |

After downloading, merge and extract the VoxCeleb2 parts:

```bash
cat vox2_dev_mp4_parta* > vox2_dev_mp4.zip
mkdir -p data/VoxCeleb2
unzip vox2_dev_mp4.zip -d data/VoxCeleb2
```

The videos in this mirror are cropped to the face region and keep a mono audio track.

Extract the V1 and V2 archives to `data/MAV-Celeb/`. Move the inner `train_set/` of the extracted V4 to `data/MAV-Celeb/V4/`, so that `faces/` and `voices/` are directly under it. The resulting layout is:

```text
data/
├── MAV-Celeb/
│   ├── v1/                  # contains faces/ and voices/
│   ├── v2/                  # contains faces/ and voices/
│   └── V4/                  # contains faces/ and voices/
└── VoxCeleb2/
    └── dev/mp4/<identity ID>/<video ID>/<clip number>.mp4
```

The training scripts look up the data through `configs/data_roots.example.json`, whose default paths match the layout above. If you keep the data elsewhere, edit the paths in that file.

### 3. Inference with the Released Checkpoints

#### 3.1 Checkpoints

| Content | Files |
|---|---|
| Embedding-head branch and its INLP directions | `embedding_head/epoch0300.pth`, `embedding_head/inlp198.npz` |
| CCA branch: FaceNet + WeSpeaker | `cca/facenet_wespeaker.npz` |
| CCA branch: ImageBind + WeSpeaker | `cca/imagebind_wespeaker.npz` |
| CCA branch: ArcFace + WeSpeaker | `cca/arcface_wespeaker.npz` |
| CCA branch: concat(DINOv2×3, ImageBind) + WeSpeaker | `cca/dinov2_imagebind_wespeaker.npz` |
| CCA branch: ImageBind + Whisper-13 | `cca/imagebind_whisper13.npz` |

Each CCA file already contains the projection of its branch, the centering mean vectors, and the directions obtained from three rounds of INLP.

#### 3.2 Trial Manifest

Create a CSV with the four columns `trial_id,subset,face_path,audio_path`. The `subset` values are `english_no_gender`, `bangla_no_gender`, `english_gender` and `bangla_gender`. Keep the original trial IDs and the row order within each subset, and use absolute media paths.

#### 3.3 Run

Extract the features and then score them:

```bash
python scripts/extract_features.py \
  --manifest data/trials.csv --config configs/encoders.example.json \
  --output features/trials.npz --device cuda:0

python scripts/score_trials.py \
  --manifest data/trials.csv --features features/trials.npz \
  --config configs/system.json --device cpu \
  --output outputs/scores.zip
```

The output ZIP contains four files in the challenge format, one per subset, with one `trial_id distance` pair per line. A smaller distance means the face and the voice are more likely to belong to the same person.

### 4. Retraining and Refitting

Retrain the embedding-head branch, then refit the five CCA branches and the INLP of every branch. Complete the weight and data downloads of Section 2 first.

#### 4.1 Training Data

**MAV-Celeb English training set.** It has 198 identities and 22,976 face–voice pairs from three sources: 56 identities of the official training set V4 (5,004 pairs), and the English parts of the external V1 (5,786 pairs) and V2 (12,186 pairs). The official V4 training set originally has 70 identities, split by identity at random (seed 1): 80% are used for training and fitting, and the other 14 identities are held out and used for neither. The manifest [`mavceleb_english_training_rows.csv`](data_lists/mavceleb_english_training_rows.csv) lists all 22,976 pairs; the rows whose `source` is `v4` form the V4 training part.

**VoxCeleb2 selection.** The VoxCeleb2 subset used to fit CCA is fixed in the manifest `data_lists/vox_selected.csv.gz`, with 119,194 entries in total, of which 117,194 belong to the training part and the remaining 2,000 are held out and not used for fitting. For the selection, the SpeechBrain language-identification model [speechbrain/lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/tree/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9) (revision `0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9`) identified the language of each utterance, and segments whose predicted language is Bengali (`bn`) or Assamese (`as`), as well as segments without a valid prediction, were discarded.

#### 4.2 Training and Fitting

Except for training, the output of each step must be a new file or directory; an existing one causes an error.

**Step 1: prepare the English training data.**

```bash
python scripts/build_media_manifest.py \
  --rows data_lists/mavceleb_english_training_rows.csv --output data/english198.csv

python scripts/extract_features.py \
  --manifest data/english198.csv --config configs/encoders.example.json \
  --output features/english198.npz --device cuda:0

python scripts/prepare_embedding_head_data.py \
  --rows data/english198.csv --features features/english198.npz \
  --output features/embedding_head_english198
```

**Step 2: prepare the VoxCeleb2 data and extract features.**

```bash
python scripts/prepare_vox.py --split train --output data/vox.csv --check-exists

python scripts/extract_features.py --manifest data/vox.csv \
  --config configs/encoders.example.json \
  --encoders facenet wespeaker imagebind arcface dinov2 whisper13 \
  --output features/vox.npz --device cuda:0
```

**Step 3: train the embedding-head branch and fit its INLP.**

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_embedding_head.py \
  --data features/embedding_head_english198 --output outputs/embedding_head
python scripts/project_training.py \
  --checkpoint outputs/embedding_head/epoch0300.pth \
  --data features/embedding_head_english198 --output features/embedding_head_training_embeddings.npz
python scripts/fit_gender.py \
  --training-projections features/embedding_head_training_embeddings.npz \
  --output outputs/embedding_head/inlp198.npz
```

Training uses a single CUDA device. If it is interrupted, run it again with the same `--output` to resume; to train a new model, use a different output directory.

**Step 4: fit the five CCA branches.**

```bash
for branch in facenet_wespeaker imagebind_wespeaker arcface_wespeaker dinov2_imagebind_wespeaker imagebind_whisper13; do
  python scripts/fit_cca.py --branch "$branch" \
    --vox-features features/vox.npz --vox-rows data/vox.csv \
    --training-features features/english198.npz --training-rows data/english198.csv \
    --output "outputs/cca/${branch}.npz"
done
```

#### 4.3 Inference with the Retrained Parameters

The layout of `outputs/` mirrors that of `checkpoints/`. Replacing `checkpoints/` with `outputs/` in `configs/system.json` gives a configuration that uses the retrained parameters:

```bash
sed 's#checkpoints/#outputs/#g' configs/system.json > configs/system_retrained.json

python scripts/score_trials.py \
  --manifest data/trials.csv --features features/trials.npz \
  --config configs/system_retrained.json --device cpu \
  --output outputs/scores_new.zip
```

## Repository Structure

The files most often used for installation, inference and reproduction:

```text
FLAG-2027-VIPL_LR-TEAM-SYSTEM/
├── README.md                    # English documentation
├── README_CN.md                 # Chinese documentation
├── requirements.txt             # Base dependencies
├── requirements-encoders.txt    # Encoder dependencies
├── configs/
│   ├── system.json              # Branches and checkpoint paths
│   ├── encoders.example.json    # Encoder source and weight paths
│   └── data_roots.example.json  # Training data roots
├── scripts/
│   ├── download_weights.py      # Download encoder weights and sources
│   ├── extract_features.py      # Extract features from images and audio
│   ├── score_trials.py          # Score trial pairs and write the ZIP
│   ├── train_embedding_head.py  # Train the embedding heads
│   └── fit_cca.py               # Fit a CCA branch
├── checkpoints/                 # Released embedding-head and CCA parameters
└── data_lists/                  # MAV-Celeb training manifest and VoxCeleb2 selection list
```
