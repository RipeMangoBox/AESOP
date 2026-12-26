# AESOP: Asymmetric Human–Camera Generation with Translation-Intensity Control (ICLR 2027)

**Jingzhong Lin<sup>1,*</sup>, Zhanke Wang<sup>2</sup>, Heng Li<sup>3</sup>, Wenxiang Liu<sup>1</sup>,**  
**Zhao Zhang<sup>1</sup>, Kecheng Tang<sup>1</sup>, Dongdong Xiang<sup>1</sup>, Changbo Wang<sup>1</sup>,**  
**Di Kang<sup>4</sup>, Chunchao Guo<sup>4</sup>, Linchao Bao<sup>4</sup>, Gaoqi He<sup>1,†</sup>**

<sup>1</sup> East China Normal University &nbsp; <sup>2</sup> Peking University  
<sup>3</sup> Sun Yat-sen University &nbsp; <sup>4</sup> Tencent

<sup>*</sup> This work was completed during an internship at Tencent.  
<sup>†</sup> Corresponding author.

[![arXiv](https://img.shields.io/badge/arXiv-2609.37229-b31b1b.svg)](https://arxiv.org/abs/2609.37229)
[![Project](https://img.shields.io/badge/Project-Page-389B9C)](https://ripemangobox.github.io/AESOP/)
[![Checkpoints](https://img.shields.io/badge/Hugging%20Face-Checkpoints-ffd21e)](https://huggingface.co/RipeMangoBox/AESOP)
[![Augmentation](https://img.shields.io/badge/Hugging%20Face-Augmentation-ffd21e)](https://huggingface.co/datasets/RipeMangoBox/AESOP-Augmentation)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

![AESOP camera generation, joint generation and translation control](assets/teaser.png)

AESOP generates a camera trajectory for a given human motion or generates both streams from captions. In both tasks, the camera follows the completed motion. Adjust `--intensity` to change how far the camera travels.

## Getting started

### 1. Set up the environment

Run the following commands from the repository root. The demos support CPU and CUDA.

```bash
conda create -n aesop python=3.12 -y
conda activate aesop
python -m pip install -r requirements.txt
```

### 2. Download the model and example

```bash
python scripts/download.py demo
```

This downloads `checkpoints/aesop.pt` (630 MB) and one paired example to `data/`.

### 3. Get the data

Choose the download for your task. The example above is enough for both demos.

| Task | Command | Download |
| --- | --- | --- |
| Evaluation | `python scripts/download.py eval` | All three checkpoints (1.89 GB), 4,053 test clips (734.5 MB) and metric models (129 MB) |
| Training data | `python scripts/download.py train` | Five [AESOP-Train](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train) archives (23.49 GB) |

Both splits come from [Pulp Motion](https://huggingface.co/datasets/robin-courant/pulpmotion-data). [PureTest](https://huggingface.co/datasets/RipeMangoBox/AESOP-PureTest) packages only the [4,053 evaluation clips](splits/pure_test_ids.txt), with caption features stored as numeric arrays and human motion aligned to camera frames. [AESOP-Train](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train) preserves the original files for the [162,760 training clips](splits/train_ids.txt). To extract the same training inputs from the five upstream archives (25.85 GB), run `python scripts/download.py train --upstream` instead.

If you already have Pulp Motion, point `data/` to the extracted features and download the [checkpoints](https://huggingface.co/RipeMangoBox/AESOP/tree/main) to `checkpoints/`.

## Demo

### Generate a camera trajectory for a given motion

```bash
ID=$(head -n 1 splits/pure_test_ids.txt)
python -m aesop.infer \
  --motion "data/smpl_rifke/$ID.npy" \
  --camera-text "data/caption_cam_clip/seq/$ID.npy" \
  --intensity 1.0 --out results/given.npz
```

### Generate human motion and a camera trajectory together

```bash
ID=$(head -n 1 splits/pure_test_ids.txt)
python -m aesop.infer --frames 100 \
  --human-text "data/caption_char_clip/seq/$ID.npy" \
  --camera-text "data/caption_cam_clip/seq/$ID.npy" \
  --intensity 1.0 --out results/joint.npz
```

Try `--intensity 0.5` or `--intensity 1.5` with a new output filename. Each `.npz` contains human motion (`human199`), camera features (`camera14`), camera-to-world matrices (`c2w`) and vertical and horizontal fields of view in radians (`fov_yx`).

For your own inputs, use 1–300 frames of unnormalized 199D SMPL-RIFKE motion and 512D CLIP token sequences. Use `--trusted-tokens` only for trusted object arrays from the original dataset.

## Evaluation

Follow the [evaluation guide](docs/evaluation.md) to install the Pulp Motion evaluator and SMPL, then run the three checkpoints on the pure-test split.

```bash
bash scripts/evaluate.sh
```

The script reports reconstruction, given-motion generation and joint generation metrics.

## Training

The [training recipe](docs/training.md) summarizes the architecture and optimization schedule, and the [DPA and IPA pair construction guide](docs/augmentation.md) documents direction-paired and intensity-paired camera augmentation.

Pre-built DPA and IPA pairs for the published split (21,101 comparisons across `dpa.zip`, 601 sources / 14.7 MB, and `ipa.zip`, 11,500 sources / 375.8 MB, with Camera14 targets, Camera64 latents encoded by `checkpoints/aesop.pt`, intensity labels, and pair metadata) are available at [AESOP-Augmentation](https://huggingface.co/datasets/RipeMangoBox/AESOP-Augmentation).

To rebuild the published split locally from the downloaded training data and released autoencoder:

```bash
python -m aesop.augmentation build --out results/pairs
```

Downloading the pre-built archives, re-calibrating (`calibrate`), re-screening with the released autoencoder (`mine`), passing custom `--calibration` thresholds, and loading pairs with `PairDataset` are detailed in [docs/augmentation.md](docs/augmentation.md). This release provides data downloading and pair construction; full training loop scripts are not included.

## License

This repository is released under the [MIT License](LICENSE). The derived datasets ([AESOP-Train](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train), [AESOP-PureTest](https://huggingface.co/datasets/RipeMangoBox/AESOP-PureTest), and [AESOP-Augmentation](https://huggingface.co/datasets/RipeMangoBox/AESOP-Augmentation)) follow the MIT License of [Pulp Motion](https://huggingface.co/datasets/robin-courant/pulpmotion-data). Third-party evaluation assets (such as SMPL) remain subject to their respective licenses.

## Citation

```bibtex
@inproceedings{lin2027aesop,
  title     = {{AESOP}: Asymmetric Human-Camera Generation with Translation-Intensity Control},
  author    = {Lin, Jingzhong and Wang, Zhanke and Li, Heng and Liu, Wenxiang
               and Zhang, Zhao and Tang, Kecheng and Xiang, Dongdong and Wang, Changbo
               and Kang, Di and Guo, Chunchao and Bao, Linchao and He, Gaoqi},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=Mzkyz1Xth3}
}
```

## Acknowledgements

We thank the authors of [ViMoGen](https://github.com/MotrixLab/ViMoGen) for the transformer design that inspired our human motion branch. We also thank [Pulp Motion](https://github.com/robincourant/pulp-motion) for the dataset and evaluation code, and the authors of [CLaTr](https://github.com/robincourant/CLaTr), [TMR](https://github.com/Mathux/TMR) and [SMPL](https://smpl.is.tue.mpg.de/) for their models.
