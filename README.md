<p align="center">
  <a href="https://2027.ieeeicassp.org/"><img src="assets/readme/icassp-2027.png" width="23%" alt="IEEE ICASSP 2027"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://mavceleb.github.io/dataset/competition.html"><img src="assets/readme/flag-2027-banner.png" width="59%" alt="FLAG Challenge 2027"></a>
</p>

<h1 align="center">Hybrid Alignment of Pretrained Encoders for Face–Voice Association Across Languages and Gender</h1>

<p align="center">
  System description for the <a href="https://mavceleb.github.io/dataset/competition.html"><strong>FLAG Challenge 2027</strong></a> · <a href="https://2027.ieeeicassp.org/"><strong>IEEE ICASSP 2027</strong></a>
</p>

<p align="center">
  <strong>English</strong> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <a href="#overview">Overview</a> | <a href="#main-results">Results</a> | <a href="#quick-start">Quick Start</a> | <a href="#4-retraining-and-refitting">Retraining</a> | <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/readme/framework.png" width="95%" alt="HAPE framework">
</p>

## Overview

**HAPE** is our system for the FLAG 2027 challenge, which evaluates face–voice association in languages unseen during training and under a same-gender constraint. It keeps pretrained encoders frozen and learns only the face–voice mapping: one branch trains embedding heads with a bidirectional cross-modal contrastive loss, and five branches solve canonical correlation analysis (CCA) projections in closed form. Iterative nullspace projection (INLP) removes gender directions for the same-gender evaluation, and the final score is the arithmetic mean of the six branch distances. See our paper for details.

## Main Results

HAPE ranked fourth in the FLAG 2027 evaluation phase, with an average equal error rate (EER) of 16.25%. Table 1 compares HAPE with the official FOP baseline. The `no_gender` setting has no gender constraint, while `gender` uses same-gender negatives. English is the heard language and Bangla is the unheard language.

**Table 1.** EER (%) in the FLAG 2027 evaluation phase. Lower is better.

| System | English no_gender | Bangla no_gender | English gender | Bangla gender | Avg. EER |
|---|---:|---:|---:|---:|---:|
| FOP (FLAG baseline) | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |
| **HAPE (ours)** | **12.24** | **13.72** | **15.87** | **23.18** | **16.25** |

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

### 2. Download Pretrained Weights

The seven learned parameter files of HAPE are included in the repository under `checkpoints/` and can be verified with `checkpoints/SHA256SUMS`, so there is nothing to download for them. What you need to download are the frozen pretrained encoders.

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

### 3. Inference with the Released Checkpoints

**Checkpoints.** The released parameters are in `checkpoints/`, and `configs/system.json` lists the six branches and their files.

<details>
<summary>Checkpoint files</summary>

| Content | Files |
|---|---|
| Embedding-head branch and its INLP directions | `embedding_head/epoch0300.pth`, `embedding_head/inlp198.npz` |
| CCA branch: FaceNet + WeSpeaker | `cca/facenet_wespeaker.npz` |
| CCA branch: ImageBind + WeSpeaker | `cca/imagebind_wespeaker.npz` |
| CCA branch: ArcFace + WeSpeaker | `cca/arcface_wespeaker.npz` |
| CCA branch: concat(DINOv2×3, ImageBind) + WeSpeaker | `cca/dinov2_imagebind_wespeaker.npz` |
| CCA branch: ImageBind + Whisper-13 | `cca/imagebind_whisper13.npz` |

Each CCA file already contains the projection of its branch, the centering mean vectors, and the directions obtained from three rounds of INLP.

</details>

**Trial manifest.** No training data is needed for inference. Create a CSV with the four columns `trial_id,subset,face_path,audio_path`. The `subset` values are `english_no_gender`, `bangla_no_gender`, `english_gender` and `bangla_gender`. Keep the original trial IDs and the row order within each subset, and use absolute media paths. The FLAG 2027 evaluation data, which is provided by the organizers, is available from the official [FLAG_2027 repository](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset).

**Run.** Extract the features and then score them:

```bash
python scripts/extract_features.py --manifest data/trials.csv
python scripts/score_trials.py --manifest data/trials.csv
```

The feature path follows the manifest name: `data/trials.csv` produces `features/trials.npz`. Scores go to `outputs/scores.zip` by default.

<details>
<summary>Optional arguments</summary>

- `extract_features.py`
  - `--output`: feature file, default `features/<manifest name>.npz`.
  - `--config`: encoder configuration, default `configs/encoders.example.json`.
  - `--device`: default `cuda:0`.
  - `--encoders`: encoders to run, default all seven; choose from `peav`, `facenet`, `wespeaker`, `imagebind`, `arcface`, `dinov2` and `whisper13`, or use `cca` for the six encoders of the CCA branches.
  - `--validate-only`: check the manifest without loading any model.
- `score_trials.py`
  - `--features`: feature file, default `features/<manifest name>.npz`.
  - `--output`: new ZIP file, default `outputs/scores.zip`.
  - `--config`: system configuration, default `configs/system.json`.
  - `--device`: default `cpu`.
  - `--components`: also write the distance of every branch to this new CSV file.

</details>

The output ZIP contains four files in the challenge format, one per subset, with one `trial_id distance` pair per line. A smaller distance means the face and the voice are more likely to belong to the same person.

### 4. Retraining and Refitting

Retrain the embedding-head branch, then refit the five CCA branches and the INLP of every branch. Complete Section 2 first.

**Data download.** The following three datasets are needed.

| Data | Purpose | Download | Location |
|---|---|---|---|
| MAV-Celeb V1, V2 | English training | [FAME'26 repository](https://github.com/mavceleb/mavceleb_baseline) | `data/MAV-Celeb/v1/`, `data/MAV-Celeb/v2/` |
| MAV-Celeb V4 | Official training set | [FLAG_2027 repository](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset) | `data/MAV-Celeb/V4/` |
| VoxCeleb2 development set | CCA fitting | [VoxCeleb2 dataset page](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) | `data/VoxCeleb2/` |

The official page no longer provides the VoxCeleb2 audio and video files. Obtain the development set in accordance with the dataset's terms of use. If your copy comes in parts `vox2_dev_mp4_partaa` through `vox2_dev_mp4_partai`, use the commands below to combine and extract them.

```bash
cat vox2_dev_mp4_parta* > vox2_dev_mp4.zip
mkdir -p data/VoxCeleb2
unzip vox2_dev_mp4.zip -d data/VoxCeleb2
```

The VoxCeleb2 videos used here are cropped to the face region and keep a mono audio track.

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

**Training data.** Retraining uses the MAV-Celeb English training set, which has 198 identities and 22,976 face–voice pairs, and a fixed selection of 119,194 VoxCeleb2 entries. Both are listed as manifests in `data_lists/`.

<details>
<summary>How the training data was built</summary>

**MAV-Celeb English training set.** It has 198 identities and 22,976 face–voice pairs from three sources: 56 identities of the official training set V4 (5,004 pairs), and the English parts of the external V1 (5,786 pairs) and V2 (12,186 pairs). The official V4 training set originally has 70 identities, split by identity at random (seed 1): 80% are used for training and fitting, and the other 14 identities are held out and used for neither. The manifest [`mavceleb_english_training_rows.csv`](data_lists/mavceleb_english_training_rows.csv) lists all 22,976 pairs; the rows whose `source` is `v4` form the V4 training part.

**VoxCeleb2 selection.** The VoxCeleb2 subset used to fit CCA is fixed in the manifest `data_lists/vox_selected.csv.gz`, with 119,194 entries in total, of which 117,194 belong to the training part and the remaining 2,000 are held out and not used for fitting. For the selection, the SpeechBrain language-identification model [speechbrain/lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/tree/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9) (revision `0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9`) identified the language of each utterance, and segments whose predicted language is Bengali (`bn`) or Assamese (`as`), as well as segments without a valid prediction, were discarded.

</details>

**Training and fitting.** Run all commands from the repository root. Each step reads the default files written by the previous one, which are listed at the end of this section. Except for training, the output of each step must be a new file or directory; an existing one causes an error.

**Step 1: prepare the English training data.**

```bash
python scripts/build_media_manifest.py
python scripts/extract_features.py --manifest data/english198.csv
python scripts/prepare_embedding_head_data.py
```

**Step 2: prepare the VoxCeleb2 data and extract features.**

```bash
python scripts/prepare_vox.py --check-exists
python scripts/extract_features.py --manifest data/vox.csv --encoders cca
```

`prepare_vox.py` drops one all-zero audio clip by default, leaving 117,193 rows for fitting the five CCA branches. `--check-exists` stops if any listed MP4 file is missing, and `--encoders cca` selects the six encoders used by those branches.

<details>
<summary>Optional arguments of <code>prepare_vox.py</code></summary>

- `--split`: `train`, `held` or `all`, default `train`.
- `--output`: new CSV file, default `data/vox.csv`.
- `--mp4-root`: VoxCeleb2 MP4 directory, default the `vox` entry of `configs/data_roots.example.json`.

</details>

**Step 3: train the embedding-head branch and fit its INLP.**

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_embedding_head.py
python scripts/project_training.py
python scripts/fit_gender.py
```

Training uses a single CUDA device. If it is interrupted, run it again to resume; to train a new model, give a different output directory with `--output`.

**Step 4: fit the five CCA branches.**

```bash
python scripts/fit_cca.py --branch all
```

The branches are fitted one after another, and each writes `outputs/cca/<branch>.npz`. To fit a single branch, replace `all` with its name: `facenet_wespeaker`, `imagebind_wespeaker`, `arcface_wespeaker`, `dinov2_imagebind_wespeaker` or `imagebind_whisper13`.

<details>
<summary>Default files read and written by each step</summary>

| Script | Reads | Writes |
|---|---|---|
| `build_media_manifest.py` | `data_lists/mavceleb_english_training_rows.csv` | `data/english198.csv` |
| `extract_features.py` | `data/english198.csv` | `features/english198.npz` |
| `prepare_embedding_head_data.py` | `data/english198.csv`, `features/english198.npz` | `features/embedding_head_english198/` |
| `prepare_vox.py` | `data_lists/vox_selected.csv.gz` | `data/vox.csv` |
| `extract_features.py` | `data/vox.csv` | `features/vox.npz` |
| `train_embedding_head.py` | `features/embedding_head_english198/` | `outputs/embedding_head/` |
| `project_training.py` | `outputs/embedding_head/epoch0300.pth`, `features/embedding_head_english198/` | `features/embedding_head_training_embeddings.npz` |
| `fit_gender.py` | `features/embedding_head_training_embeddings.npz` | `outputs/embedding_head/inlp198.npz` |
| `fit_cca.py` | `features/vox.npz`, `data/vox.csv`, `features/english198.npz`, `data/english198.csv` | `outputs/cca/<branch>.npz` |

Every default can be overridden with the explicit path arguments of the script; see `--help`. If an input is missing, the script stops and names the step that creates it.

</details>

**Inference with the retrained parameters.** The layout of `outputs/` mirrors that of `checkpoints/`. Replacing `checkpoints/` with `outputs/` in `configs/system.json` gives a configuration that uses the retrained parameters:

```bash
sed 's#checkpoints/#outputs/#g' configs/system.json > configs/system_retrained.json
python scripts/score_trials.py --manifest data/trials.csv --config configs/system_retrained.json --output outputs/scores_new.zip
```

If `features/trials.npz` is missing, run the feature extraction command in Section 3 first.

## Repository Structure


<details>
<summary>Main files and directories</summary>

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

</details>

## Citation

If you use this code or its content in your research, please cite:

```bibtex
@misc{cheng2026hape,
  title        = {HAPE: Hybrid Alignment of Pretrained Encoders for Face--Voice Association Across Languages and Gender},
  author       = {Cheng, Shuokun and Yang, Shuang and Fan, Yuheng and Shan, Shiguang},
  year         = {2026},
  howpublished = {\url{https://github.com/CUGfreshman/FLAG-2027-VIPL_LR-TEAM-SYSTEM}}
}
```
