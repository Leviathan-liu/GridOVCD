<h1 align="center">GridOVCD</h1>

<p align="center"><strong>Open-Vocabulary Change Detection via Grid Aggregation and Occupancy Reasoning</strong></p>
<p align="center">Feiyang Liu · Nanqing Liu · Wanghao Sun · Yanfeng Liu · Yu Sun · Zhanxuan Hu · Heng-Chao Li</p>
<p align="center"><a href="#installation">Installation</a> · <a href="#datasets">Datasets</a> · <a href="#evaluation">Evaluation</a> · <a href="#results">Results</a></p>

Given two aligned remote sensing images and a text query, GridOVCD locates where the target appeared or disappeared. A single frozen SAM 3 provides the visual features and text-guided masks for both dates. No task-specific training is required.

![GridOVCD pipeline for a pair of images and a text query](docs/images/overview.png)

## Key features

- **Grid-Based Feature Aggregation (GFA)** pools neighboring features at each date before computing cosine dissimilarity. This reduces sensitivity to small spatial offsets.
- **Semantic Occupancy Reasoning (SOR)** uses evidence of persistence to filter false detections and evidence of a semantic transition to recover missed parts of changed regions.
- **Shared computation across queries.** On SECOND, all six queries reuse the same visual features and dissimilarity map. Each query has its own candidate masks and occupancy decisions.

## Installation

Run the following commands from the repository root in Bash on Linux. Inference requires an NVIDIA GPU with BF16 support. The repository includes the SAM 3 source in [sam3/](sam3/).

```bash
conda create -n gridovcd python=3.11 -y
conda activate gridovcd
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

Obtain `sam3.pt` from [Meta's SAM 3 model page](https://huggingface.co/facebook/sam3) after access is granted. Set these paths in the same shell. Existing datasets and checkpoints can stay where they are.

```bash
export DATA="$PWD/datasets"
export CKPT="$PWD/sam3_checkpoint/sam3.pt"
```

## Datasets

The links lead to dataset or benchmark pages. Paths are relative to `$DATA`. Each image pair and its masks must share the same PNG filename. The commands below specify each test directory explicitly with `--data-root`.

| Download | Test pairs | Input size | Evaluation folders |
|:---|---:|:---:|:---|
| [LEVIR-CD](https://justchenhao.github.io/LEVIR/) | 128 | 1024 × 1024 | `LEVIR-CD/test/{A,B,label}` |
| [WHU-CD-512](https://github.com/yogurts-sy/Seg2Change) | 660 | 512 × 512 | `WHU-CD-512/test/{A,B,label}` |
| [S2Looking](https://github.com/S2Looking/Dataset) | 1,000 | 1024 × 1024 | `S2Looking/test/{Image1,Image2,label}` |
| [SECOND](https://captain-whu.github.io/SCD/) | 1,694 | 512 × 512 | `SECOND/derived/omni_test/` |

### LEVIR-CD

Use the original test split. Keep the 1024 × 1024 images intact. The evaluator processes each pair as four aligned, non-overlapping 512 × 512 tiles on both LEVIR-CD and S2Looking. Both construction and demolition count as building change.

### WHU-CD-512

Use `WHU-CD-512.zip` from the [Seg2Change benchmark archive](https://pan.baidu.com/s/1Z4NQER5-w0bEgbzIPUXNQw?pwd=evwx) (code `evwx`). Extract the test split without resizing or re-encoding the PNGs. Other WHU-CD splits may differ in coverage and tile size.

The following command checks the [660 filenames](splits/whu_test.txt) and the bytes of both images and each mask against our evaluation copy.

```bash
python tools/verify_whu.py --data-root "$DATA/WHU-CD-512/test"
```

### S2Looking

Use the combined masks in `label/` from the [test archive](https://pan.baidu.com/s/101wSo-uQu-ovxRTqNbCgMA) (code `25Ao`). We verified that their foreground equals the union of nonblack pixels in `label1/` and `label2/` across all 1,000 pairs. If both directional folders are available, you can repeat the check.

```bash
python tools/verify_s2looking.py --data-root "$DATA/S2Looking/test"
```

### SECOND

Start with the **color-coded change annotations**. Place `T1/`, `T2/`, `GT_T1_COLORED/` and `GT_T2_COLORED/` under `$DATA/SECOND/test/`. The converter also accepts `im1/`, `im2/`, `label1/` and `label2/` with the same RGB encoding.

```bash
python tools/prepare_second.py --source "$DATA/SECOND/test" \
  --output "$DATA/SECOND/derived/omni_test"
```

The [converter](tools/prepare_second.py) creates six single-channel masks per pair with values 0 and 1. At an annotated change pixel, a class is positive if it occurs at either date. A tree-to-building change contributes to both queries. A building-to-building change annotated in the source remains positive for building. White denotes unchanged pixels. The surface query uses `ground_label_cvt/`.

The output directory must be new. Images are linked by default, so keep the source in place. Add `--copy-images` to copy them instead. To check the labels in memory, replace `--output "$DATA/SECOND/derived/omni_test"` with `--check-only`.

<details>
<summary>SECOND color mapping and expected positive pixel counts</summary>

| Query | RGB | Mask folder | Positive pixels |
|:---|:---|:---|---:|
| Building | 128, 0, 0 | `building_label_cvt` | 53,276,305 |
| Tree | 0, 255, 0 | `tree_label_cvt` | 10,597,413 |
| Water | 0, 0, 255 | `water_label_cvt` | 2,215,031 |
| Low vegetation | 0, 128, 0 | `low_vegetation_label_cvt` | 40,496,140 |
| Non-vegetated surface | 128, 128, 128 | `ground_label_cvt` | 66,682,931 |
| Playground | 255, 0, 0 | `playground_label_cvt` | 1,120,571 |

</details>

## Evaluation

First check that the file lists and pair counts match the [configurations](configs/). These checks run without loading the model.

```bash
python evaluate.py --config configs/cfg_levir_cd.py --data-root "$DATA/LEVIR-CD/test" --check-only
python evaluate.py --config configs/cfg_whu_cd.py --data-root "$DATA/WHU-CD-512/test" --check-only
python evaluate.py --config configs/cfg_s2looking.py --data-root "$DATA/S2Looking/test" --check-only
python evaluate.py --config configs/cfg_second_*.py --data-root "$DATA/SECOND/derived/omni_test" --check-only
```

Run each benchmark with a fresh output path. Keep the SECOND wildcard unquoted so Bash passes all six queries together.

```bash
# LEVIR-CD
python evaluate.py --config configs/cfg_levir_cd.py \
  --data-root "$DATA/LEVIR-CD/test" --checkpoint "$CKPT" --output runs/levir

# WHU-CD-512
python evaluate.py --config configs/cfg_whu_cd.py \
  --data-root "$DATA/WHU-CD-512/test" --checkpoint "$CKPT" --output runs/whu

# S2Looking
python evaluate.py --config configs/cfg_s2looking.py \
  --data-root "$DATA/S2Looking/test" --checkpoint "$CKPT" --output runs/s2looking

# SECOND
python evaluate.py --config configs/cfg_second_*.py \
  --data-root "$DATA/SECOND/derived/omni_test" --checkpoint "$CKPT" --output runs/second
```

Each run saves aggregate scores in `metrics.csv`, pair-level statistics in `per_pair.csv` and the effective settings in `resolved_config.json`.

## Results

Change-class scores from the original experiments. SECOND reports the unweighted mean of six per-query scores.

| Dataset | IoU (%) | F1 (%) |
|:---|---:|---:|
| LEVIR-CD | 74.39 | **85.32** |
| WHU-CD-512 | 82.67 | **90.51** |
| S2Looking | 33.62 | **50.33** |
| SECOND | 33.12 | **48.95** |

The released prompt groups and candidate thresholds reflect exploratory sensitivity sweeps on the test splits. These settings have no independent validation. The visual dissimilarity threshold is shared across queries.

## Acknowledgments

We thank the authors of [SAM 3](https://github.com/facebookresearch/sam3) and [OmniOVCD](https://github.com/Erxucomeon/OmniOVCD). See the [SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) and the [OmniOVCD license](LICENSE-OmniOVCD) for the respective upstream components.
