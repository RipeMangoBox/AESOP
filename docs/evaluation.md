# Evaluation

## Prepare the evaluator

Run the commands below from the AESOP repository root on a CUDA machine. Install the [Pulp Motion](https://github.com/robincourant/pulp-motion) evaluation dependencies alongside AESOP.

```bash
git clone https://github.com/robincourant/pulp-motion.git external/pulp-motion
python -m pip install lightning torchmetrics torchtyping einops evo smplx
python scripts/download.py eval
```

Obtain the neutral body model from [SMPL](https://smpl.is.tue.mpg.de/) and put it at `checkpoints/metrics/smpl/SMPL_NEUTRAL.pkl`. For models serialized with Chumpy, use a compatible SMPL environment. The downloader retrieves the extra joint regressor and the frozen CLaTr and TMR encoders from [Pulp Motion Models](https://huggingface.co/robin-courant/pulpmotion-models).

```text
checkpoints/
├── aesop.pt
├── aesop_2.pt
├── aesop_3.pt
└── metrics/
    ├── clatr/
    ├── tmr/
    └── smpl/
        ├── J_regressor_extra.npy
        └── SMPL_NEUTRAL.pkl
data/
├── smpl_rifke/
├── traj/
├── intrinsics/
├── cam_segments/
├── proj_joints/
├── caption_cam_clip/seq/
├── caption_char_clip/seq/
└── caption_char_distillbert/seq/
```

## Run evaluation

```bash
bash scripts/evaluate.sh
```

Each run writes a separate `metrics.json` under `runs/`. Choose a new directory for subsequent evaluations with `bash scripts/evaluate.sh runs/second`. To use the original Pulp Motion object arrays, add `--trusted-tokens` after the output directory only if you trust their source.

To run a quick check on the first 32 examples with one checkpoint:

```bash
python -m aesop.evaluate --smoke --output runs/check
```
