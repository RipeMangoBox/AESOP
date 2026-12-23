"""Run a single clip with final AESOP weights."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .features import decode_camera, read_tokens
from .pipeline import AESOP


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("checkpoints/aesop.pt"))
    p.add_argument("--camera-text", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--motion", type=Path, help="PulpMotion unnormalized smpl_rifke .npy")
    group.add_argument("--human-text", type=Path)
    p.add_argument("--frames", type=int, help="Required for joint generation")
    p.add_argument("--intensity", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--trusted-tokens", action="store_true", help="Permit trusted NumPy object arrays"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.suffix != ".npz" or args.out.exists():
        p.error("Use a fresh .npz output path")
    if args.human_text and not args.frames:
        p.error("Set --frames for joint generation")
    if args.motion and args.frames is not None:
        p.error("Given-human generation uses the motion length. Omit --frames.")
    model = AESOP(args.weights, args.device)
    camera = read_tokens(args.camera_text, trusted=args.trusted_tokens)
    if args.motion:
        h = torch.tensor(
            np.load(args.motion, allow_pickle=False), dtype=torch.float32, device=args.device
        )
        if h.ndim != 2 or h.shape[1] != 199 or not torch.isfinite(h).all():
            p.error("Expected finite raw [frames,199] features")
        lengths = [len(h)]
        condition = {"motions": [(h - model.ae.human_mean) / model.ae.human_std]}
    else:
        lengths = [args.frames]
        condition = {"human_text": [read_tokens(args.human_text, trusted=args.trusted_tokens)]}
    h, c = model.generate(lengths, [camera], intensity=args.intensity, seed=args.seed, **condition)[0]
    raw = h * model.ae.human_std + model.ae.human_mean
    poses, fov = decode_camera(c, raw, model.ae)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        human199=raw.cpu().numpy(),
        camera14=c.cpu().numpy(),
        c2w=poses.cpu().numpy(),
        fov_yx=fov.cpu().numpy(),
        intensity=args.intensity,
    )
    print(f"Wrote {len(h)} frames to {args.out}")


if __name__ == "__main__":
    main()
