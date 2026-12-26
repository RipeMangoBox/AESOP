# Training recipe

The public split contains 162,760 training sequences and 4,053 pure-test sequences. The ordered files under `splits/` identify paired human and camera records.

Download the five training modalities with `python scripts/download.py train`. The [AESOP training split](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train) contains human motion, camera poses, intrinsics and two CLIP caption features. The files retain their original Pulp Motion contents and paths. To select the same IDs directly from [Pulp Motion](https://huggingface.co/datasets/robin-courant/pulpmotion-data), run `python scripts/download.py train --upstream` instead.

Allow 44.37 GB for the selected files in addition to the cached archives. Both sources provide the five base modalities. Continuation pairs are available pre-built under [AESOP-Train/augmentation](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train/tree/main/augmentation) or can be constructed locally using `python -m aesop.augmentation` (see the [DPA and IPA construction guide](augmentation.md)).

## Optimization

| Component | Optimizer updates | Batch | Peak learning rate | Fixed components |
|---|---:|---:|---:|---|
| Human autoencoder | 210,000 | 128 | 5e-5 | None |
| Camera autoencoder | 210,000 | 128 | 5e-5 | Human autoencoder |
| Human flow | 105,000 | 128 | 2e-4 | Autoencoders |
| Camera flow on original pairs | 105,000 | 128 | 1e-4 | Autoencoders and human flow |
| Direction-pair continuation | 35,000 | 120 | 2e-5 | Autoencoders and human flow |
| Direction and intensity pairs | 15,000 | 120 | 2e-5 | Autoencoders and human flow |

The final phase also trains the intensity MLP at 1e-4. The two autoencoders use AdamW with betas (0.9, 0.999), zero weight decay and a 1,000-update warmup followed by cosine decay to 1e-6 in each phase. The flows use AdamW with betas (0.9, 0.95), weight decay 0.01, gradient clipping at 1 and EMA decay 0.9999. The human flow warms up for 2,000 updates and reduces its rate tenfold at update 80,000. Original camera training uses a constant learning rate. Continuation uses BF16 and a 1,000-update warmup.

## Architecture

Both encoders are noncausal. Four frames form one latent time step. Human and camera latent widths are 128 and 64. The human decoder reads only human latents. The camera decoder reads their concatenation. Both flows use 12 transformer blocks of width 512 with eight heads. In the camera stream, text attention precedes human attention. The intensity MLP maps the centered intensity and its square through a bias-free 64-unit hidden layer to the 512-dimensional time condition.

## Pair construction

The continuation data use 601 direction sources (DPA), 8,000 translation-active sources (IPA active), and 2,000 low-translation sources (IPA null), plus 1,000 active and 500 null development sources (21,101 comparisons total). Pair members share flow time, noise, human context, and the text-drop decision. Download the pre-built pairs from [AESOP-Train/augmentation](https://huggingface.co/datasets/RipeMangoBox/AESOP-Train/tree/main/augmentation) or see the [DPA and IPA construction guide](augmentation.md) for local building, calibration, mining, and `PairDataset` usage. The released inference checkpoint already incorporates both continuations.
