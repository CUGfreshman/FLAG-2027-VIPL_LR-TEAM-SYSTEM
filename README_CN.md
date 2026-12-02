<p align="center">
  <a href="https://2027.ieeeicassp.org/"><img src="assets/readme/icassp-2027.png" width="23%" alt="IEEE ICASSP 2027 会议标志"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://mavceleb.github.io/dataset/competition.html"><img src="assets/readme/flag-2027-banner.png" width="59%" alt="FLAG Challenge 2027 竞赛横幅"></a>
</p>

<h1 align="center">Hybrid Alignment of Pretrained Encoders for Face–Voice Association Across Languages and Gender</h1>

<p align="center">
  <a href="https://mavceleb.github.io/dataset/competition.html"><strong>FLAG Challenge 2027</strong></a> · <a href="https://2027.ieeeicassp.org/"><strong>IEEE ICASSP 2027</strong></a> 系统说明
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#概述">概述</a> | <a href="#主要结果">主要结果</a> | <a href="#快速开始">快速开始</a> | <a href="#4-重新训练和拟合">重新训练</a> | <a href="#引用">引用</a>
</p>

<p align="center">
  <img src="assets/readme/framework.png" width="95%" alt="HAPE framework">
</p>

## 概述

**HAPE** 是我们面向 FLAG 2027 挑战赛的系统，该挑战赛评测人脸—声音关联在训练中未出现的语言上的表现，以及同性别约束下的表现。HAPE 保持预训练编码器冻结，只学习人脸与声音之间的映射：一个分支训练嵌入头，采用双向跨模态对比损失；另外五个分支闭式求解典型相关分析（CCA）投影。针对同性别评测，HAPE 用迭代零空间投影（INLP）移除性别方向，最终得分是六个分支距离的算术平均。详见我们的论文。

## 主要结果

HAPE 在 FLAG 2027 评估阶段排名第四，平均等错误率（EER）为 16.25%。表 1 将 HAPE 与官方基线 FOP 做了对比。`no_gender` 设置没有性别约束，`gender` 使用同性别负样本。English 为已听语言，Bangla 为未听语言。

**表 1.** FLAG 2027 评估阶段的 EER（%），越低越好。

| 系统 | English no_gender | Bangla no_gender | English gender | Bangla gender | 平均 EER |
|---|---:|---:|---:|---:|---:|
| FOP（FLAG 基线） | 29.10 | 32.90 | 39.40 | 39.90 | 35.32 |
| **HAPE（本系统）** | **12.24** | **13.72** | **15.87** | **23.18** | **16.25** |

## 快速开始

本仓库有两种用法：使用已发布的检查点运行推理（第 1 至 3 节），或重新训练和拟合（第 1、2、4 节）。

### 1. 环境配置

需要 Linux 或 WSL、Python 3.12，以及用于解码视频和音频的 FFmpeg 和 FFprobe。克隆仓库并安装依赖：

```bash
git clone https://github.com/CUGfreshman/FLAG-2027-VIPL_LR-TEAM-SYSTEM.git
cd FLAG-2027-VIPL_LR-TEAM-SYSTEM

python3.12 -m venv .venv
source .venv/bin/activate

# 安装 CUDA 12.8 版 PyTorch
python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-encoders.txt -e .
```

提取特征和训练需要 CUDA。请保留整个仓库，`scripts/`、`configs/`、`checkpoints/` 和 `vendor/` 不包含在安装包中。

<details>
<summary>只在 CPU 上对已提取的特征打分</summary>

把上面的两条 `pip install` 命令换成：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
```

</details>

### 2. 下载预训练权重

HAPE 自身的 7 个参数文件已随仓库提供，位于 `checkpoints/`，可用 `checkpoints/SHA256SUMS` 校验，不需要下载。需要下载的是冻结的预训练编码器。

一条命令下载全部编码器权重（约 12 GB）到 `weights/`，并把 ImageBind 和 InsightFace 的源码克隆到 `external/`：

```bash
python scripts/download_weights.py
```

已下载的文件会被跳过，中断后重新运行即可续传。只下载部分编码器时，用 `--only` 指定，例如 `--only peav facenet`。

<details>
<summary>手动下载</summary>

| 编码器 | 下载链接 | 保存位置 | 大小 |
|---|---|---|---|
| PE-AV Base | [facebook/pe-av-base](https://huggingface.co/facebook/pe-av-base/tree/1c4c329b78d80a18d860ebfb05daebff4bc44518)，版本 `1c4c329b78d80a18d860ebfb05daebff4bc44518`，下载除 `README.md` 外的全部文件 | `weights/pe-av-base/` | 4.1 GB |
| FaceNet | [VGGFace2 权重](https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt) | `weights/facenet/20180402-114759-vggface2.pt` | 112 MB |
| WeSpeaker | [Wespeaker/wespeaker-voxceleb-resnet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e)，版本 `f0c48c298fd835726c27956a5d617bad7115627e`，只需要 `avg_model` | `weights/wespeaker/avg_model` | 45 MB |
| ImageBind | [imagebind_huge.pth](https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth) | `weights/imagebind/imagebind_huge.pth` | 4.8 GB |
| ArcFace | [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip)，解压后只需要 `det_10g.onnx` 和 `w600k_r50.onnx` | `weights/arcface/buffalo_l/` | 289 MB |
| DINOv2 Large | [facebook/dinov2-large](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)，版本 `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`，只需要 `model.safetensors`、`config.json` 和 `preprocessor_config.json` | `weights/dinov2-large/` | 1.2 GB |
| Whisper Large v3 | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1)，版本 `06f233fe06e710322aca913c1bc4249a0d71fce1`，只需要编码器部分，用下面的脚本提取 | `weights/whisper-large-v3-encoder/` | 约 1.3 GB |

Whisper 的编码器和 ImageBind、InsightFace 的源码用下面的命令获取：

```bash
python scripts/download_whisper_encoder.py --output weights/whisper-large-v3-encoder

mkdir -p external
git clone https://github.com/facebookresearch/ImageBind.git external/imagebind
git -C external/imagebind checkout --detach 53680b02d7e37b19b124fa37bae4b6c98c38f5be
git clone https://github.com/deepinsight/insightface.git external/insightface
git -C external/insightface checkout --detach c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52
```

`configs/encoders.example.json` 已指向上面的保存位置，不需要修改。适配器直接从 `external/` 加载源码，不要把它们当作 Python 包安装。

</details>

### 3. 使用检查点推理

**检查点。** 发布的参数位于 `checkpoints/`，`configs/system.json` 列出了六个分支及其文件。

<details>
<summary>检查点文件</summary>

| 内容 | 文件 |
|---|---|
| 嵌入头分支及其 INLP 方向 | `embedding_head/epoch0300.pth`、`embedding_head/inlp198.npz` |
| CCA 分支：FaceNet + WeSpeaker | `cca/facenet_wespeaker.npz` |
| CCA 分支：ImageBind + WeSpeaker | `cca/imagebind_wespeaker.npz` |
| CCA 分支：ArcFace + WeSpeaker | `cca/arcface_wespeaker.npz` |
| CCA 分支：concat(DINOv2×3, ImageBind) + WeSpeaker | `cca/dinov2_imagebind_wespeaker.npz` |
| CCA 分支：ImageBind + Whisper-13 | `cca/imagebind_whisper13.npz` |

每个 CCA 文件已包含该分支的投影、中心化均值向量和三轮 INLP 得到的方向。

</details>

**评测配对清单。** 推理不需要训练数据。构建包含 `trial_id,subset,face_path,audio_path` 四列的 CSV。`subset` 取值为 `english_no_gender`、`bangla_no_gender`、`english_gender` 和 `bangla_gender`。保留各子集内的原始配对 ID 和行顺序，媒体路径须为绝对路径。FLAG 2027 的评测数据由组委会提供，可从官方的 [FLAG_2027 仓库](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset) 获取。

**运行。** 依次提取特征和打分：

```bash
python scripts/extract_features.py --manifest data/trials.csv
python scripts/score_trials.py --manifest data/trials.csv
```

特征路径随清单文件名变化，例如 `data/trials.csv` 对应 `features/trials.npz`。评分默认写入 `outputs/scores.zip`。

<details>
<summary>可选参数</summary>

- `extract_features.py`
  - `--output`：特征文件，默认 `features/<清单文件名>.npz`。
  - `--config`：编码器配置，默认 `configs/encoders.example.json`。
  - `--device`：默认 `cuda:0`。
  - `--encoders`：要运行的编码器，默认全部七个，可选 `peav`、`facenet`、`wespeaker`、`imagebind`、`arcface`、`dinov2`、`whisper13`，也可用 `cca` 表示 CCA 分支用到的六个编码器。
  - `--validate-only`：只检查评测清单，不加载任何模型。
- `score_trials.py`
  - `--features`：特征文件，默认 `features/<清单文件名>.npz`。
  - `--output`：新的 ZIP 文件，默认 `outputs/scores.zip`。
  - `--config`：系统配置，默认 `configs/system.json`。
  - `--device`：默认 `cpu`。
  - `--components`：同时把每个分支的距离写入这个新的 CSV 文件。

</details>

输出 ZIP 含四个符合竞赛格式的文件，每个子集一个，每行为 `trial_id distance`。距离越小，人脸和语音越可能来自同一人。

### 4. 重新训练和拟合

重新训练嵌入头分支，并重新拟合五个 CCA 分支和各分支的 INLP。请先完成第 2 节。

**数据下载。** 需要下面三份数据。

| 数据 | 用途 | 下载链接 | 保存位置 |
|---|---|---|---|
| MAV-Celeb V1、V2 | 英语训练 | [FAME'26 仓库](https://github.com/mavceleb/mavceleb_baseline) | `data/MAV-Celeb/v1/`、`data/MAV-Celeb/v2/` |
| MAV-Celeb V4 | 官方训练集 | [FLAG_2027 仓库](https://github.com/SwapnilKhandoker101/FLAG_2027#dataset) | `data/MAV-Celeb/V4/` |
| VoxCeleb2 开发集 | CCA 拟合 | [VoxCeleb页面](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html) | `data/VoxCeleb2/` |

官方页面目前已不再提供 VoxCeleb2 的音视频文件，请按数据集的使用条款自行获取开发集。如果得到的数据是 `vox2_dev_mp4_partaa` 至 `vox2_dev_mp4_partai` 的分卷，请合并并解压：

```bash
cat vox2_dev_mp4_parta* > vox2_dev_mp4.zip
mkdir -p data/VoxCeleb2
unzip vox2_dev_mp4.zip -d data/VoxCeleb2
```

这里使用的 VoxCeleb2 视频已按人脸区域裁剪，保留单声道音轨。

将 V1、V2 压缩包解压到 `data/MAV-Celeb/`。将 V4 解压后的内层 `train_set/` 移到 `data/MAV-Celeb/V4/`，确保其下直接包含 `faces/` 和 `voices/`。全部完成后，目录如下：

```text
data/
├── MAV-Celeb/
│   ├── v1/                  # 含 faces/ 和 voices/
│   ├── v2/                  # 含 faces/ 和 voices/
│   └── V4/                  # 含 faces/ 和 voices/
└── VoxCeleb2/
    └── dev/mp4/<identity ID>/<video ID>/<clip number>.mp4
```

训练脚本通过 `configs/data_roots.example.json` 查找数据，其中的默认路径与上面的目录一致。如果你把数据放在别处，修改该文件中的路径即可。

**训练数据。** 重新训练使用 MAV-Celeb 英语训练集和固定选出的 VoxCeleb2 子集。前者有 198 个身份、22,976 个人脸—声音配对，后者共 119,194 条，两者都以清单形式放在 `data_lists/` 中。

<details>
<summary>训练数据的构成</summary>

**MAV-Celeb 英语训练集。** 共 198 个身份、22,976 个人脸—声音配对，来自三部分：官方训练集 V4 的 56 个身份（5,004 个配对），以及外部数据 V1（5,786 个配对）和 V2（12,186 个配对）的英语部分。官方 V4 训练集原有 70 个身份，按身份随机划分（随机种子为 1），80% 用于训练和拟合，其余 14 个身份留出，不参与训练和拟合。清单 [`mavceleb_english_training_rows.csv`](data_lists/mavceleb_english_training_rows.csv) 列出了全部 22,976 个配对，其中 `source` 为 `v4` 的行就是 V4 的训练部分。

**VoxCeleb2 选样。** 用于拟合 CCA 的 VoxCeleb2 子集已固定在清单 `data_lists/vox_selected.csv.gz` 中，共 119,194 条，其中 117,194 条属于训练部分，其余 2,000 条留出，不参与拟合。选样时，用 SpeechBrain 的语种识别模型 [speechbrain/lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa/tree/0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9)（版本 `0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9`）识别每条语音的语种，剔除预测语种为孟加拉语（`bn`）或阿萨姆语（`as`）的片段，以及没有有效预测的片段。

</details>

**训练与拟合。** 所有命令都在仓库根目录运行。每一步默认读取上一步写出的文件，具体路径列在本节末尾。除训练外，各步的输出必须是新文件或新目录，已存在会报错。

**第一步：准备英语训练数据。**

```bash
python scripts/build_media_manifest.py
python scripts/extract_features.py --manifest data/english198.csv
python scripts/prepare_embedding_head_data.py
```

**第二步：准备 VoxCeleb2 数据并提取特征。**

```bash
python scripts/prepare_vox.py --check-exists
python scripts/extract_features.py --manifest data/vox.csv --encoders cca
```

`prepare_vox.py` 默认剔除一条全零音频，留下 117,193 行供五个 CCA 分支拟合。`--check-exists` 在清单中有 MP4 文件不存在时报错并停止，`--encoders cca` 选择这五个分支用到的六个编码器。

<details>
<summary><code>prepare_vox.py</code> 的可选参数</summary>

- `--split`：`train`、`held` 或 `all`，默认 `train`。
- `--output`：新的 CSV 文件，默认 `data/vox.csv`。
- `--mp4-root`：VoxCeleb2 的 MP4 目录，默认取 `configs/data_roots.example.json` 中的 `vox` 项。

</details>

**第三步：训练嵌入头分支，并拟合它的 INLP。**

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_embedding_head.py
python scripts/project_training.py
python scripts/fit_gender.py
```

训练使用单个 CUDA 设备。中断后重新运行即可续训，训练新模型请用 `--output` 指定另一个输出目录。

**第四步：拟合五个 CCA 分支。**

```bash
python scripts/fit_cca.py --branch all
```

五个分支依次拟合，每个分支写出 `outputs/cca/<分支名>.npz`。只拟合一个分支时，把 `all` 换成分支名：`facenet_wespeaker`、`imagebind_wespeaker`、`arcface_wespeaker`、`dinov2_imagebind_wespeaker` 或 `imagebind_whisper13`。

<details>
<summary>各步默认读写的文件</summary>

| 脚本 | 读取 | 写出 |
|---|---|---|
| `build_media_manifest.py` | `data_lists/mavceleb_english_training_rows.csv` | `data/english198.csv` |
| `extract_features.py` | `data/english198.csv` | `features/english198.npz` |
| `prepare_embedding_head_data.py` | `data/english198.csv`、`features/english198.npz` | `features/embedding_head_english198/` |
| `prepare_vox.py` | `data_lists/vox_selected.csv.gz` | `data/vox.csv` |
| `extract_features.py` | `data/vox.csv` | `features/vox.npz` |
| `train_embedding_head.py` | `features/embedding_head_english198/` | `outputs/embedding_head/` |
| `project_training.py` | `outputs/embedding_head/epoch0300.pth`、`features/embedding_head_english198/` | `features/embedding_head_training_embeddings.npz` |
| `fit_gender.py` | `features/embedding_head_training_embeddings.npz` | `outputs/embedding_head/inlp198.npz` |
| `fit_cca.py` | `features/vox.npz`、`data/vox.csv`、`features/english198.npz`、`data/english198.csv` | `outputs/cca/<分支名>.npz` |

所有默认值都可以用脚本的显式路径参数覆盖，见 `--help`。输入文件缺失时，脚本会报错并指出应先运行哪一步。

</details>

**使用重新训练的参数推理。** `outputs/` 的目录结构与 `checkpoints/` 一致。把 `configs/system.json` 里的 `checkpoints/` 换成 `outputs/`，就得到使用重新训练参数的配置：

```bash
sed 's#checkpoints/#outputs/#g' configs/system.json > configs/system_retrained.json
python scripts/score_trials.py --manifest data/trials.csv --config configs/system_retrained.json --output outputs/scores_new.zip
```

如果还没有 `features/trials.npz`，先运行第 3 节的特征提取命令。

## 仓库结构


<details>
<summary>主要文件和目录</summary>

安装、推理和复现时常用的文件如下。

```text
FLAG-2027-VIPL_LR-TEAM-SYSTEM/
├── README.md                    # 英文说明
├── README_CN.md                 # 中文说明
├── requirements.txt             # 基础依赖
├── requirements-encoders.txt    # 编码器依赖
├── configs/
│   ├── system.json              # 分支及检查点路径
│   ├── encoders.example.json    # 编码器源码和权重路径
│   └── data_roots.example.json  # 训练数据根目录
├── scripts/
│   ├── download_weights.py      # 下载编码器权重和源码
│   ├── extract_features.py      # 从图像和音频提取特征
│   ├── score_trials.py          # 给配对打分并生成 ZIP
│   ├── train_embedding_head.py  # 训练嵌入头
│   └── fit_cca.py               # 拟合 CCA 分支
├── checkpoints/                 # 已发布的嵌入头和 CCA 参数
└── data_lists/                  # MAV-Celeb 训练清单和 VoxCeleb2 选样清单
```

</details>

## 引用

如果在研究中使用了本仓库的代码或内容，请引用：

```bibtex
@misc{cheng2026hape,
  title        = {HAPE: Hybrid Alignment of Pretrained Encoders for Face--Voice Association Across Languages and Gender},
  author       = {Cheng, Shuokun and Yang, Shuang and Fan, Yuheng and Shan, Shiguang},
  year         = {2026},
  howpublished = {\url{https://github.com/CUGfreshman/FLAG-2027-VIPL_LR-TEAM-SYSTEM}}
}
```
