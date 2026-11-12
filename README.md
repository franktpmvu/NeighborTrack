# NeighborTrack

**English** | [中文](#中文說明)

[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/neighbortrack-improving-single-object/visual-object-tracking-on-got-10k)](https://paperswithcode.com/sota/visual-object-tracking-on-got-10k?p=neighbortrack-improving-single-object)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/neighbortrack-improving-single-object/visual-object-tracking-on-lasot)](https://paperswithcode.com/sota/visual-object-tracking-on-lasot?p=neighbortrack-improving-single-object)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/neighbortrack-improving-single-object/visual-object-tracking-on-trackingnet)](https://paperswithcode.com/sota/visual-object-tracking-on-trackingnet?p=neighbortrack-improving-single-object)
[![PWC](https://img.shields.io/endpoint.svg?url=https://paperswithcode.com/badge/neighbortrack-improving-single-object/visual-object-tracking-on-uav123)](https://paperswithcode.com/sota/visual-object-tracking-on-uav123?p=neighbortrack-improving-single-object)

Official Python code for
**[NeighborTrack: Single Object Tracking by Bipartite Matching With Neighbor Tracklets and Its Applications to Sports](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/html/Chen_NeighborTrack_Single_Object_Tracking_by_Bipartite_Matching_With_Neighbor_Tracklets_CVPRW_2023_paper.html)**
*CVPR 2023 Workshops (9th International Workshop on Computer Vision in Sports, CVsports)*

Earlier version: [NeighborTrack: Improving Single Object Tracking by Bipartite Matching with Neighbor Tracklets (arXiv:2211.06663)](https://arxiv.org/abs/2211.06663)

📺 [Demo videos](https://www.youtube.com/playlist?list=PLhJHN1Q0397Kr1n-3Zs084Wn0KPPL_s47)

---

## Method overview

![NeighborTrack method overview](figures/method.jpg)

*(a) Using appearance only, the occluded target is matched to the wrong candidate. (b) NeighborTrack also tracks the neighbor; bipartite matching assigns each candidate correctly.*

NeighborTrack is a post-processing step for any single object tracker: it keeps tracklets of the target's look-alike neighbors, checks each candidate by tracking it backward (cycle consistency), and picks the target with bipartite matching. **No retraining, no extra data.**

## Main results

OSTrack384 with and without NeighborTrack:

| Benchmark | Metric | OSTrack384 | + NeighborTrack |
|---|---|---|---|
| LaSOT | AUC | 71.90 | **72.25** |
| GOT-10K | AO | 73.94 | **75.73** |
| TrackingNet | Success | 83.58 | **83.79** (τ=18) |
| UAV123 | AUC | 72.17 | **72.56** (τ=27) |
| OTB100 | AUC | 69.27 | **69.74** (τ=27) |
| VOT2022-ST | EAO | 0.538 | **0.564** |

τ = number of frames used for backward tracking (default 9). Results with TransT, Ocean, and NCC trackers are in the full results.

<details>
<summary><b>Full results (all metrics, τ settings, FPS, other trackers)</b></summary>

[Models and raw results (Google Drive)](https://drive.google.com/drive/folders/1GXyEdmwkyfPP7oKoSAcFfYTuXzWwG5ch?usp=share_link)

### LaSOT, GOT-10K, TrackingNet, UAV123, OTB100 (baseline: official OSTrack code)

|LaSOT|AUC|OP50|OP75|Precision|Norm Precision|
|---|---|---|---|---|---|
|OSTrack384| 71.90 | 82.91 | 72.50 | 77.65 | 81.40 |
|OSTrack384 + NeighborTrack| **72.25** | **83.33** | **72.70** | **78.05** | **81.82** |

|[GOT-10K](http://got-10k.aitestunion.com/leaderboard)|AO|SR0.50|SR0.75|Hz|
|---|---|---|---|---|
|OSTrack384| 73.94 | 83.63 | 72.16 | 7.00 fps |
|OSTrack384 + NeighborTrack| **75.73** | **85.72** | **73.29** | 2.99 fps |
|OSTrack384 (GOT-10K train only)| 74.19 | 83.98 | 71.58 | 3.88 fps |
|OSTrack384 (GOT-10K train only) + NeighborTrack| 74.53 | 84.25 | 71.54 | 4.07 fps |

|[TrackingNet](https://eval.ai/web/challenges/challenge-page/1805/leaderboard/4225)|Success|Precision|Normalized Precision|Coverage|
|---|---|---|---|---|
|OSTrack384| 83.58 | 82.94 | 88.05 | 100 |
|OSTrack384 + NeighborTrack (τ=9)| 83.73 | 83.16 | 88.23 | 100 |
|OSTrack384 + NeighborTrack (τ=18)| **83.79** | **83.24** | **88.30** | 100 |

|UAV123|AUC|OP50|OP75|Precision|Norm Precision|FPS|
|---|---|---|---|---|---|---|
|OSTrack384| 72.17 | 87.24 | 68.09 | 92.59 | 88.06 | 3.83 |
|OSTrack384 + NeighborTrack (τ=9)| 71.52 | 86.41 | 67.47 | 91.86 | 87.27 | 2.11 |
|OSTrack384 + NeighborTrack (τ=27)| **72.56** | **87.75** | **68.15** | **93.37** | **88.51** | 1.31 |

> UAV123 contains long-term videos that need more temporal information. With the standard τ=9 the AUC does not improve, so we use τ=27 on the whole dataset.

|OTB100|AUC|OP50|OP75|Precision|Norm Precision|FPS|
|---|---|---|---|---|---|---|
|OSTrack384| 69.27 | 85.42 | 56.39 | 89.62 | 84.38 | 3.91 |
|OSTrack384 + NeighborTrack (τ=9)| 69.54 | 85.52 | 56.40 | 90.21 | 84.68 | 1.98 |
|OSTrack384 + NeighborTrack (τ=27)| **69.74** | **85.88** | **56.49** | **90.42** | **84.87** | 1.23 |

### VOT2022-ST (different base trackers)

|Tracker|EAO|A|R|
|---|---|---|---|
|OSTrack384| 0.538 | 0.779 | 0.824 |
|OSTrack384 + NeighborTrack| **0.564** | 0.779 | **0.845** |
|Ocean| 0.484 | 0.703 | 0.823 |
|Ocean + NeighborTrack| 0.486 | 0.703 | 0.822 |
|TransT_N2| 0.493 | 0.780 | 0.775 |
|TransT_N2 + NeighborTrack| **0.519** | 0.781 | **0.808** |
|TransT_N4| 0.486 | 0.779 | 0.771 |
|TransT_N4 + NeighborTrack| **0.518** | 0.777 | **0.810** |
|NCC| 0.102 | 0.564 | 0.208 |
|NCC + NeighborTrack| **0.127** | 0.549 | **0.266** |

</details>

## Citation

```bibtex
@InProceedings{Chen_2023_CVPR,
    author    = {Chen, Yu-Hsi and Wang, Chien-Yao and Yang, Cheng-Yun and Chang, Hung-Shuo and Lin, Youn-Long and Chuang, Yung-Yu and Liao, Hong-Yuan Mark},
    title     = {NeighborTrack: Single Object Tracking by Bipartite Matching With Neighbor Tracklets and Its Applications to Sports},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2023},
    pages     = {5138-5147}
}
```

## Overview

Single object trackers (SOT) often jump to a similar-looking object when the target is occluded or changes appearance.
**NeighborTrack** is a **post-processing** method that fixes this:

- It takes the candidates the tracker already produces (high-confidence boxes around the target = **neighbors**) and keeps short tracklets for them.
- It tracks each candidate **backward in time** and checks **cycle consistency** — a correct candidate should lead back to the target's own past track.
- It assigns candidates to tracklets with **bipartite matching**, so the target is not confused with its neighbors.

Key properties:
- **No retraining and no extra data** — it only uses the tracker's own confidence scores.
- **Tracker-agnostic** — tested with OSTrack, TransT, Ocean, and a simple NCC tracker.

## Quick start

### 1. Install

Tested with: Python 3.7.7, CUDA 10.1, NVIDIA driver 465.19.01.

```shell
pip install munkres==1.1.4
pip install shapely
```

Other packages depend on your base tracker. For OSTrack:

```shell
cd trackers/ostrack
sh example_ostrack_install.sh
```

Full environment example: [`requirements_230828.txt`](requirements_230828.txt)

### 2. Download models and datasets

Download from [Google Drive](https://drive.google.com/drive/folders/1GXyEdmwkyfPP7oKoSAcFfYTuXzWwG5ch?usp=share_link) and put the files in place following [`model_download_setting.md`](model_download_setting.md).

Then set the dataset and model root in [`trackers/ostrack/lib/test/evaluation/local.py`](trackers/ostrack/lib/test/evaluation/local.py).
More details: [OSTrack user guide](https://github.com/botaoye/OSTrack).

### 3. Run NeighborTrack with OSTrack

Working directory: `trackers/ostrack/`

**LaSOT / GOT-10K**

```shell
cd /your_path/trackers/ostrack/
sh test.sh
# or
# LaSOT
python tracking/test.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor --dataset lasot --threads 24 --num_gpus 8 --neighbor 1
# python tracking/analysis_results.py

# GOT-10K
python tracking/test.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor --dataset got10k_test --threads 16 --num_gpus 8 --neighbor 1
# GOT-10K (model trained on GOT-10K train set only)
python tracking/test.py ostrack vitb_384_mae_ce_32x4_got10k_ep100_neighbor --dataset got10k_test --threads 16 --num_gpus 8 --neighbor 1
```

**VOT challenge**

```shell
vot test ostrackNeighbor
vot test ostrackNeighborAR
vot evaluate --workspace ./vot2022st ostrackNeighbor
vot analysis --workspace vot2022st ostrackNeighbor

vot evaluate --workspace ./vot2021 ostrackNeighborAR
vot analysis --workspace vot2021 ostrackNeighborAR
```

- Workspace setup example: [`example_vot_toolkit.sh`](example_vot_toolkit.sh)
- Tracker config: [`trackers.ini`](trackers/ostrack/trackers.ini), [`ostrack_384_vot_neighbor.py`](trackers/ostrack/tracking/ostrack_384_vot_neighbor.py)
- How to create VOT2020 / 2021 / 2022-ST workspaces: [VOT toolkit](https://github.com/votchallenge/toolkit)

**Your own video**

```shell
sh video_test.sh
# or
python tracking/video_demo_neighbor.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor ./cup1.avi \
   --optional_box 1109 531 82 135 --save_results --debug 1 --save_img
# --optional_box: ground-truth box [x y w h] in the first frame
```

## Use NeighborTrack with your own tracker

### 1. Add 3 functions to your tracker

`initialize`, `track_neighbor`, and `update_center`.

- Simple example (VOT NCC tracker): [before](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/example_ncc_tracker.py#L14) → [after](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/example_ncc_tracker.py#L51)
- OSTrack example: [tracker.py](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/ostrack/lib/test/evaluation/tracker.py#L328)
- Details: [`CreateNeededFunction.md`](CreateNeededFunction.md)

> ⚠️ **You need two independent tracker instances (forward and reverse).**
> SOT models keep an internal memory of the target. If one tracker does both forward and backward tracking, its memory changes and the forward result can no longer come back to the original answer — even if NeighborTrack doesn't modify the output.

### 2. Call it

- Initialize: [ostrack_384_vot_neighbor.py#L63](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/ostrack/tracking/ostrack_384_vot_neighbor.py#L63)
- Get the tracking result: [ostrack_384_vot_neighbor.py#L70](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/ostrack/tracking/ostrack_384_vot_neighbor.py#L70)

Inputs:
- `tracker`, `invtracker`: forward / reverse trackers (OSTrack in the example; replace with yours)
- `region = [x, y, w, h]` (x, y = top-left corner)
- `image`: your model's input format, e.g. for OSTrack `numpy.array(img[h, w, 3 (RGB)])`

### Troubleshooting: `No module named xxx`

Add these 3 paths in `tracking/test.py`:

```python
{}/NeighborTrack/trackers/ostrack/lib/test/tracker
{}/NeighborTrack/trackers/ostrack/tracking
{}            # = the parent folder of NeighborTrack
```

## Acknowledgements

Parts of the code come from
[OSTrack](https://github.com/botaoye/OSTrack),
[TransT](https://github.com/chenxin-dlut/TransT),
[VOT toolkit](https://github.com/votchallenge/toolkit),
[Ocean](https://github.com/JudasDie/SOTS/tree/master),
[pytracking](https://github.com/visionml/pytracking),
[MixFormer](https://github.com/MCG-NJU/MixFormer),
[Kalman filter](https://github.com/RahmadSadli/2-D-Kalman-Filter), and
[Soft-NMS](https://github.com/bharatsingh430/soft-nms).
Thanks to these projects.

---

<a id="中文說明"></a>

# 中文說明

[English](#neighbortrack) | **中文**

論文官方 Python 程式碼：
**[NeighborTrack: Single Object Tracking by Bipartite Matching With Neighbor Tracklets and Its Applications to Sports](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/html/Chen_NeighborTrack_Single_Object_Tracking_by_Bipartite_Matching_With_Neighbor_Tracklets_CVPRW_2023_paper.html)**
（CVPR 2023 Workshops，第 9 屆 CVsports 運動電腦視覺研討會）

舊版：[arXiv:2211.06663](https://arxiv.org/abs/2211.06663)　｜　📺 [Demo 影片](https://www.youtube.com/playlist?list=PLhJHN1Q0397Kr1n-3Zs084Wn0KPPL_s47)

## 主要結果

方法圖、結果表與 BibTeX 請見上方 [Main results](#main-results) 與 [Citation](#citation)：加上 NeighborTrack 後，OSTrack384 在 LaSOT AUC 71.90 → **72.25**、GOT-10K AO 73.94 → **75.73**、VOT2022-ST EAO 0.538 → **0.564**，且不需重新訓練。

## 簡介

單一物件追蹤（SOT）在目標被遮擋或外觀改變時，常會跳到長得很像的其他物件上。
**NeighborTrack** 是一個**後處理方法**，用來修正這個問題：

- 利用追蹤器本身產生的候選框（目標附近信心分數高的框 = **鄰居**），為它們維持短軌跡（tracklet）。
- 對每個候選框**往回追蹤**，檢查**循環一致性**：正確的候選框應該能追回目標自己過去的軌跡。
- 用**二分圖匹配**把候選框分配給各軌跡，避免把目標和鄰居搞混。

特點：
- **不用重新訓練、不需額外資料**，只用追蹤器原本的信心分數。
- **不限追蹤器**：已在 OSTrack、TransT、Ocean 和簡單的 NCC 追蹤器上驗證。

## 模型下載

模型與原始結果：[Google Drive](https://drive.google.com/drive/folders/1GXyEdmwkyfPP7oKoSAcFfYTuXzWwG5ch?usp=share_link)

## 快速開始

### 1. 安裝環境

測試環境：Python 3.7.7、CUDA 10.1、NVIDIA driver 465.19.01。

```shell
pip install munkres==1.1.4
pip install shapely
```

其他套件依你使用的追蹤器而定。以 OSTrack 為例：

```shell
cd trackers/ostrack
sh example_ostrack_install.sh
```

完整環境範例：[`requirements_230828.txt`](requirements_230828.txt)

### 2. 下載模型與資料集

從 [Google Drive](https://drive.google.com/drive/folders/1GXyEdmwkyfPP7oKoSAcFfYTuXzWwG5ch?usp=share_link) 下載，依 [`model_download_setting.md`](model_download_setting.md) 放到對應路徑。
接著在 [`trackers/ostrack/lib/test/evaluation/local.py`](trackers/ostrack/lib/test/evaluation/local.py) 設定資料集與模型根目錄。

### 3. 執行（OSTrack + NeighborTrack）

工作目錄：`trackers/ostrack/`

```shell
# LaSOT
python tracking/test.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor --dataset lasot --threads 24 --num_gpus 8 --neighbor 1
# GOT-10K
python tracking/test.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor --dataset got10k_test --threads 16 --num_gpus 8 --neighbor 1
# 自己的影片（--optional_box 是第一幀的目標框 [x y w h]）
python tracking/video_demo_neighbor.py ostrack vitb_384_mae_ce_32x4_ep300_neighbor ./cup1.avi \
   --optional_box 1109 531 82 135 --save_results --debug 1 --save_img
```

VOT challenge 的指令請見上方 [Quick start](#quick-start)。

## 套用到自己的追蹤器

1. 在追蹤器中加入 3 個函式：`initialize`、`track_neighbor`、`update_center`。範例與說明見 [`CreateNeededFunction.md`](CreateNeededFunction.md)。
2. 依 [ostrack_384_vot_neighbor.py](https://github.com/franktpmvu/NeighborTrack/blob/c889695427a2288b42e31cd0f9e0f7e509244729/trackers/ostrack/tracking/ostrack_384_vot_neighbor.py#L63) 初始化並取得追蹤結果。
   - `tracker`、`invtracker`：正向／反向追蹤器
   - `region = [x, y, w, h]`（x、y 為左上角）
   - `image`：模型輸入格式，例如 OSTrack 為 `numpy.array(img[h, w, 3 (RGB)])`

> ⚠️ **需要兩個獨立的追蹤器實例（正向與反向）。**
> SOT 模型會記住目標。若用同一個追蹤器同時做正向和反向追蹤，它的記憶會被改掉，正向結果就回不到原本的答案。

**出現 `No module named xxx`**：在 `tracking/test.py` 加入上方 [Troubleshooting](#troubleshooting-no-module-named-xxx) 列的 3 個路徑。

## 致謝與引用

程式部分來自 OSTrack、TransT、VOT toolkit、Ocean、pytracking、MixFormer 等專案（連結見上方 [Acknowledgements](#acknowledgements)），感謝原作者。
引用格式請見上方 [Citation](#citation)。
