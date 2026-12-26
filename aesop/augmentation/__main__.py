"""Construct AESOP direction (DPA) and intensity (IPA) training pairs."""

import argparse
import json
from pathlib import Path

import torch

from .build import build, read_manifest
from .calibrate import calibrate, load_calibration
from .mine import mine
from .screen import load_ae

SPLITS = Path(__file__).resolve().parents[2] / "splits"


def _resolve_captions(path):
    if path is not None:
        return path
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            "robin-courant/pulpmotion-data",
            "tars/caption_cam.tar.gz",
            repo_type="dataset",
        )
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    replay = commands.add_parser(
        "build", help="Write camera targets for selected sources"
    )
    replay.add_argument("--manifest", type=Path, default=SPLITS / "augmentation.tsv")
    replay.add_argument(
        "--calibration",
        type=Path,
        help="Optional calibration JSON from calibrate (defaults to paper IPA thresholds)",
    )
    replay.add_argument(
        "--clip-text",
        action="store_true",
        help="Also encode DPA prompts with OpenAI CLIP",
    )

    cal = commands.add_parser(
        "calibrate", help="Calibrate DPA and IPA screening thresholds"
    )
    screen = commands.add_parser(
        "mine", help="Calibrate thresholds and select DPA and IPA sources"
    )
    screen.add_argument(
        "--calibration",
        type=Path,
        help="Optional calibration JSON from calibrate (calibrates from scratch if omitted)",
    )
    for cmd in (cal, screen):
        cmd.add_argument(
            "--captions",
            type=Path,
            help="Pulp Motion caption_cam.tar.gz (downloaded if omitted)",
        )
        cmd.add_argument("--workers", type=int, default=1)

    for cmd in (replay, cal, screen):
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--weights", type=Path, default=Path("checkpoints/aesop.pt"))
        cmd.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output path: {args.out}")
    torch.set_num_threads(1)
    train_ids = (SPLITS / "train_ids.txt").read_text().splitlines()

    if args.command == "build":
        ae = load_ae(args.weights)
        rows = read_manifest(args.manifest, train_ids)
        thresholds = (
            load_calibration(args.calibration)["ipa"] if args.calibration else None
        )
        counts = build(
            rows,
            args.data,
            args.out,
            ae,
            clip_text=args.clip_text,
            thresholds=thresholds,
        )
        print(json.dumps(counts, indent=2))
        return

    if args.workers < 1:
        parser.error("--workers must be positive")
    captions = _resolve_captions(args.captions)

    if args.command == "calibrate":
        result = calibrate(train_ids, args.data, captions, args.weights, workers=args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        calibration = load_calibration(args.calibration) if args.calibration else None
        rows, summary = mine(
            train_ids,
            args.data,
            captions,
            args.weights,
            workers=args.workers,
            calibration=calibration,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as out:
            out.write("sample_id\tsplit\tkind\n")
            for row in rows:
                out.write("\t".join(row) + "\n")
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(f"Wrote {len(rows):,} sources to {args.out}")


if __name__ == "__main__":
    main()
