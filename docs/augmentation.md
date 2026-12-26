# DPA and IPA Pair Construction

AESOP constructs two paired camera augmentations on top of the Pulp Motion training split while keeping the human motion stream unchanged:

- **DPA (Direction-Paired Augmentation):** pairs single-direction Truck (left/right) and Dolly (in/out) shots with their opposite-direction geometric reflections and minimal-pair direction prompts.
- **IPA (Intensity-Paired Augmentation):** pairs translation-active clips with lower- and higher-intensity scaled trajectories (plus low-translation null clips whose camera stays fixed under alternating non-unit intensity labels).

You can either download the pre-built paper split directly from Hugging Face, rebuild it locally with `build`, or run `calibrate` and `mine` to re-screen all 162,760 training clips from scratch with the released autoencoder.

## Download pre-built pairs (recommended)

The published split is available on Hugging Face under [`RipeMangoBox/AESOP-Train/augmentation`](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train/tree/main/augmentation). It follows the paper's formal source manifest ([`splits/augmentation.tsv`](../splits/augmentation.tsv)) and contains **21,101 comparisons** in total, including Camera14 targets, unnormalized Camera64 latents encoded by the released `checkpoints/aesop.pt` autoencoder, intensity labels, and pair metadata (plus precomputed CLIP prompt tokens for DPA).

| Archive | Sources | Comparisons | Size | Contents |
| --- | ---: | ---: | ---: | --- |
| `augmentation/dpa.zip` | 601 | 601 (train) | 14.7 MB | Factual & opposite Camera14/Camera64 targets, paired prompts, and `prompts.npz` |
| `augmentation/ipa.zip` | 11,500 | 18,000 train + 2,500 dev | 375.8 MB | Active (`factual`/`low`/`high`) and null (`factual`) Camera14/Camera64 targets and intensity labels |

```bash
hf download RipeMangoBox/AESOP-Train --repo-type dataset --include "augmentation/*" --local-dir .
cd augmentation
sha256sum -c SHA256SUMS
unzip dpa.zip
unzip ipa.zip
```

Human motion (`smpl_rifke`) and IPA camera caption features (`caption_cam_clip`) come from the base training download (`python scripts/download.py train`).

## Build the paper split locally

`build` with the default manifest ([`splits/augmentation.tsv`](../splits/augmentation.tsv)) replays the published 601 DPA + 11,500 IPA source split locally on CPU. Run from the repository root after [installing the dependencies](../README.md#getting-started):

```bash
python scripts/download.py demo
python scripts/download.py train
python -m aesop.augmentation build --out results/pairs
```

The builder reads `smpl_rifke`, `traj`, and `intrinsics` from `data/`, and encodes Camera64 latents with the autoencoder in `checkpoints/aesop.pt`. Override defaults with `--data`, `--weights`, `--manifest`, and `--calibration`. Choose a fresh output path for each run.

Every ID in [`splits/augmentation.tsv`](../splits/augmentation.tsv) belongs to [`splits/train_ids.txt`](../splits/train_ids.txt) (disjoint from the pure-test split). Within IPA, train and dev splits hold out entire source videos, and DPA sources are excluded from both IPA subsets.

| Source type | Train sources | Dev sources | Pairs per source | Total comparisons |
| --- | ---: | ---: | --- | ---: |
| DPA Truck | 226 | 0 | Factual vs. opposite lateral direction | 226 |
| DPA Dolly | 375 | 0 | Factual vs. opposite radial direction | 375 |
| IPA active | 8,000 | 1,000 | Factual vs. weaker (`low`) and factual vs. stronger (`high`) | 18,000 |
| IPA null | 2,000 | 500 | Same camera at unit and alternating non-unit intensities | 2,500 |

For a quick smoke test on a subset, copy the TSV header and selected rows into a separate file and pass `--manifest path/to/subset.tsv`.

### Optional CLIP prompt embeddings for DPA

By default, `build` writes DPA prompt string pairs to `index.jsonl`. To also precompute unpooled ViT-B/32 CLIP token sequences into `prompts.npz` (required if you load DPA samples directly through `PairDataset`, and already included in `dpa.zip`), install OpenAI CLIP and pass `--clip-text`:

```bash
python -m pip install torchvision==0.22.1 git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6
python -m aesop.augmentation build --clip-text --out results/pairs
```

## Output format and `PairDataset`

Each split (`train/` and `dev/`) contains an `index.jsonl` manifest and one `<sample_id>.npz` per source. Camera features have shape `[T, 14]` (30 fps), and each matching `*_z` array stores the unnormalized camera latent of shape `[ceil(T/4), 64]`. Both pair members share the same human motion (trimmed to `frames`), flow time, noise, and text-dropout decision during training.

- **DPA:** stores `factual` and `opposite`, the inclusive event interval `[start, end]`, and three minimal-pair direction prompt templates (differing in a single direction word).
- **IPA active:** stores `factual`, `low`, and `high`, each with its continuous intensity label `a` and retry index; both members reuse the original camera caption tokens at `data/<camera_text>`.
- **IPA null:** stores only `factual` and references it as both members. Call `aesop.augmentation.ipa.null_intensity(sample_id, occurrence)` with `occurrence = 0, 1, ...` on successive exposures to alternate weaker and stronger non-unit labels.

Use [`aesop.augmentation.pairs.PairDataset`](../aesop/augmentation/pairs.py) to load comparisons together with raw human motion and caption tokens. Because the official `AESOP-Train` / Pulp Motion base dataset stores `caption_cam_clip/seq/*.npy` as NumPy object arrays, pass `trusted_tokens=True` when reading IPA pairs against the trusted official dataset:

```python
from aesop.augmentation.pairs import PairDataset

# Using the pre-built Hugging Face archives (augmentation/dpa and augmentation/ipa):
dpa_ds = PairDataset("augmentation/dpa", "data", split="train")
# Enable trusted_tokens=True only for the trusted official Pulp Motion / AESOP-Train dataset.
ipa_ds = PairDataset("augmentation/ipa", "data", split="train", trusted_tokens=True)

dpa_sample = dpa_ds.get(0, template=0)
ipa_sample = ipa_ds.get(0, occurrence=0)

# Or using a single locally built directory (built with --clip-text):
all_ds = PairDataset("results/pairs", "data", split="train", trusted_tokens=True)
sample = all_ds.get(0, template=0, occurrence=0)
# sample keys: sample_id, human199 [T, 199], camera14 [2, T, 14],
#              camera64 [2, ceil(T/4), 64], camera_text (tok0, tok1),
#              intensity [2], frames
```

Normalize `human199` and `camera64` using the statistics stored in `checkpoints/aesop.pt` inside the training loop.

## Calibrate and mine from scratch

Whereas `build` with the default manifest replays the published **601 DPA + 11,500 IPA** paper split, `mine` recalibrates screening thresholds and re-screens all 162,760 training clips using the released autoencoder in `checkpoints/aesop.pt`. Because reconstruction gates depend on the autoencoder weights, freshly mining with `checkpoints/aesop.pt` selects **595 DPA + 11,500 IPA** sources (8,000/1,000 active and 2,000/500 null).

To keep custom calibration, mining, and target construction completely consistent, save the calibration file once and pass `--calibration` to both `mine` and `build`:

```bash
# 1. Calibrate IPA pilot thresholds and the DPA reconstruction MSE gate
python -m aesop.augmentation calibrate --workers 8 --out results/calibration.json

# 2. Screen all 162,760 training clips with the calibrated thresholds
python -m aesop.augmentation mine --workers 8 \
  --calibration results/calibration.json --out results/mined.tsv

# 3. Materialize pairs using the same manifest and calibrated IPA thresholds
python -m aesop.augmentation build \
  --manifest results/mined.tsv --calibration results/calibration.json --out results/pairs-mined
```

(`mine` can also run without `--calibration`, in which case it calibrates thresholds automatically before scanning.)

`calibrate` and `mine` stream raw camera text captions from [Pulp Motion `caption_cam.tar.gz`](https://huggingface.co/datasets/robin-courant/pulpmotion-data/blob/main/tars/caption_cam.tar.gz) (pass `--captions /path/to/caption_cam.tar.gz` to use a local copy).

- **Threshold calibration ([`calibrate.py`](../aesop/augmentation/calibrate.py)):**
  - *DPA reconstruction gate:* filters whole-shot single-direction captions with consistent endpoint displacement response, evaluates factual Camera14 reconstruction MSE with the autoencoder, and sets the gate to $2 \times q_{0.995}$ (floored at $10^{-6}$).
  - *IPA pilot thresholds:* takes the first 1,000 training IDs in deterministic SHA-256 rank order; sets the active path threshold to $\max(0.25\text{ m}, q_{0.20})$ among preliminary active clips, and sets maximum distance, speed, acceleration, and jerk caps to the $99.5\text{th}$ percentiles across the pilot subset.

## Acceptance criteria

### DPA ([`dpa.py`](../aesop/augmentation/dpa.py))

| Stage | Criteria |
| --- | --- |
| Source event | Whole-shot single Truck/Dolly caption; contiguous span $\ge 45$ frames; same-sign velocity fraction $\ge 0.80$; signed net displacement / path $\ge 0.60$; displacement $\ge 0.20\text{ m}$ (and $\ge 0.10\,\rho_{t_s}$ for Dolly); no secondary event. |
| Target geometry | Opposite human distance $> 0.25\text{ m}$; opposite/original response ratio $\in [0.80, 1.25]$; rotation and FOV unchanged; Truck vertical shift $\le 10^{-5}\text{ m}$ and radial relative change $\le 0.10$; Dolly radial-direction change $\le 0.05^\circ$. |
| Framing & effect | No zero-visible frame; visibility $\ge 0.80$; opposite visibility drop $\le 0.05$; Truck center shift $\ge 0.08$ image width or viewpoint change $\ge 6^\circ$; Dolly peak box-height ratio change $\ge 0.12$. |
| Reconstruction | Opposite Camera14 MSE $\le$ calibrated gate; both direction signs preserved; decoded/raw response ratios $\in [0.70, 1.30]$; framing preserved with decoded effect $\ge 1$ and retention $\ge 0.70$. |

### IPA ([`ipa.py`](../aesop/augmentation/ipa.py))

| Stage | Criteria |
| --- | --- |
| Source selection | Duration $\ge 1\text{ s}$; source visibility $\ge 0.80$; human distance $\ge 0.25\text{ m}$; excludes DPA sources. Active: smooth path $\ge$ calibrated path threshold, span $\ge 0.15\text{ m}$, max-step/path $\le 0.20$. Null: smooth path $\le 0.10\text{ m}$. |
| Trajectory scaling | 11-frame triangular low-pass decomposes smooth displacement and residual motion, scaled by $a$ and $\min(a, 1)$ about frame 0. Deterministic bin sampling with up to 8 retries per side (`low` and `high`). |
| Magnitude & direction | Active only: $\lvert\text{path ratio} - a\rvert \le 0.08$; $\lvert\text{path ratio} - \text{speed ratio}\rvert \le 0.03$; direction cosine $\ge 0.90$ for $a \ge 0.25$; $\lvert a - 1\rvert \times \text{original path} \ge 0.15\text{ m}$. |
| Dynamics & framing | Active only: p95 speed, acceleration, and jerk $\le$ calibrated pilot caps; human distance $\in [0.25\text{ m},\,\text{calibrated max}]$; visibility decrease $\le 0.05$; severe-outscreen increase $\le 0.03$. |
| Reconstruction | Active only: decoded path-ratio error $\le 0.15$ for both `low` and `high`. |

## Tests

Run the offline unit tests from the repository root:

```bash
python -m unittest discover -s tests
```
