"""Calibrate DPA and IPA screening thresholds from public training data."""

import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import dpa, ipa
from .geometry import load_shot
from .screen import load_ae, reconstruct

SPLITS = Path(__file__).resolve().parents[2] / "splits"
MIXED = re.compile(
    r"\b(?:then|followed|after|before|half|portion|finally|ends?|starts?|begins?)\b|[,;]",
    re.IGNORECASE,
)
WHOLE_SHOT = re.compile(
    r"(?:throughout|during) (?:the )?(?:entire )?(?:shot|duration)|for (?:the )?entire (?:shot|duration)",
    re.IGNORECASE,
)

_DATA = None
_AE = None


def _init_worker(data, weights):
    global _DATA, _AE
    torch.set_num_threads(1)
    _DATA = Path(data)
    _AE = load_ae(weights)


def calibration_label(text):
    """High-confidence whole-shot caption filter for the DPA MSE calibration pool."""
    text = " ".join(text.strip().lower().split())
    if not WHOLE_SHOT.search(text) or MIXED.search(text):
        return None
    phrases = {
        "truck_left": ("trucks left", "trucking left"),
        "truck_right": ("trucks right", "trucking right"),
        "dolly_in": ("push-in", "push in"),
        "dolly_out": ("pull-out", "pull out"),
    }
    hits = [
        label for label, words in phrases.items() if any(word in text for word in words)
    ]
    return hits[0] if len(hits) == 1 else None


def response_features(shot):
    window = max(1, min(8, len(shot.camera) // 5))
    relative = shot.camera[:, 2:5] * shot.distance_std + shot.distance_mean
    first, last = relative[:window].mean(0), relative[-window:].mean(0)
    return [float(last[0] - first[0]), float(last.norm() - first.norm())]


def calibration_candidates(features, labels):
    matrix = torch.tensor([features[sid] for sid in labels], dtype=torch.float32)
    scale = matrix.abs().median(0).values.clamp_min(0.02)
    selected = []
    for sid, label in labels.items():
        axis = int(label.startswith("dolly"))
        if dpa.SIGN[label] * features[sid][axis] > 0.10 * float(scale[axis]):
            selected.append(sid)
    return selected, scale.tolist()


def pilot_ids(train_ids):
    return sorted(train_ids, key=lambda sid: ipa.rank("cts-source-v1", sid))[:1000]


def quantile(values, q):
    return float(torch.quantile(torch.tensor(values, dtype=torch.float32), q))


def pilot_thresholds(records):
    active = [row for row in records if ipa.classify_source(row, 0.25) == "active"]
    if len(active) < 20:
        raise ValueError("Pilot contains fewer than 20 active candidates")
    return {
        "active_path_m": max(0.25, quantile([row["path_m"] for row in active], 0.20)),
        "distance_max_m": quantile([row["distance_max_m"] for row in records], 0.995),
        **{key: quantile([row[key] for row in records], 0.995) for key in ipa.DYNAMICS},
    }


def mse_threshold(values):
    return max(1e-6, 2 * quantile(values, 0.995))


def load_calibration(path):
    """Load and validate a calibration JSON produced by calibrate."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not isinstance(data.get("ipa"), dict):
        raise ValueError(f"Invalid calibration file (missing ipa thresholds): {path}")
    required = ("active_path_m", "distance_max_m", *ipa.DYNAMICS)
    missing = [key for key in required if key not in data["ipa"]]
    if missing:
        raise ValueError(f"Calibration file missing IPA keys: {', '.join(missing)}")
    ipa_values = {key: float(data["ipa"][key]) for key in required}
    if any(not torch.isfinite(torch.tensor(v)) or v <= 0 for v in ipa_values.values()):
        raise ValueError(f"Non-positive or non-finite IPA threshold in {path}")
    result = {"ipa": ipa_values}
    if "dpa_mse" in data:
        if not isinstance(data["dpa_mse"], dict) or "threshold" not in data["dpa_mse"]:
            raise ValueError(f"Invalid dpa_mse section in {path}")
        threshold = float(data["dpa_mse"]["threshold"])
        if not torch.isfinite(torch.tensor(threshold)) or threshold <= 0:
            raise ValueError(f"Non-positive or non-finite DPA MSE threshold in {path}")
        result["dpa_mse"] = {**data["dpa_mse"], "threshold": threshold}
    return result


@torch.inference_mode()
def _measure_row(task):
    sid, need_response, need_pilot = task
    shot = load_shot(_DATA, sid, _AE)
    feat = response_features(shot) if need_response else None
    stats = ipa.source_statistics(shot) if need_pilot else None
    return sid, feat, stats


@torch.inference_mode()
def _mse_row(sid):
    shot = load_shot(_DATA, sid, _AE)
    decoded = reconstruct([shot], _AE)[0]
    return float((shot.camera - decoded.camera).square().mean())


def calibrate(train_ids, data, captions, weights, *, workers=1):
    """Calibrate IPA pilot thresholds and the DPA reconstruction MSE gate."""
    strict = dpa.caption_labels(captions, train_ids, parser=calibration_label)
    pilot = pilot_ids(train_ids)
    pilot_set = set(pilot)
    tasks = [
        (sid, sid in strict, sid in pilot_set)
        for sid in dict.fromkeys((*strict, *pilot))
    ]
    if workers == 1:
        _init_worker(data, weights)
        measured = list(map(_measure_row, tasks))
        features = {sid: feat for sid, feat, _ in measured if feat is not None}
        stats = {sid: st for sid, _, st in measured if st is not None}
        selected, _ = calibration_candidates(features, strict)
        values = list(map(_mse_row, selected))
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(data, weights),
        ) as pool:
            measured = list(pool.map(_measure_row, tasks, chunksize=32))
            features = {sid: feat for sid, feat, _ in measured if feat is not None}
            stats = {sid: st for sid, _, st in measured if st is not None}
            selected, _ = calibration_candidates(features, strict)
            values = list(pool.map(_mse_row, selected, chunksize=32))

    return {
        "ipa": pilot_thresholds([stats[sid] for sid in pilot]),
        "dpa_mse": {
            "count": len(values),
            "q995": quantile(values, 0.995),
            "threshold": mse_threshold(values),
        },
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("checkpoints/aesop.pt"))
    parser.add_argument(
        "--captions",
        type=Path,
        help="Pulp Motion caption_cam.tar.gz (downloaded if omitted)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output path: {args.out}")
    captions = args.captions
    if captions is None:
        from huggingface_hub import hf_hub_download

        captions = Path(
            hf_hub_download(
                "robin-courant/pulpmotion-data",
                "tars/caption_cam.tar.gz",
                repo_type="dataset",
            )
        )
    torch.set_num_threads(1)
    result = calibrate(
        (SPLITS / "train_ids.txt").read_text().splitlines(),
        args.data,
        captions,
        args.weights,
        workers=args.workers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
