"""Replay the published selection, or materialize a newly mined manifest."""

import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import dpa, ipa
from .geometry import load_shot


def read_manifest(path, train_ids):
    allowed, seen = set(train_ids), set()
    rows = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream, delimiter="\t")
        if next(reader, None) != ["sample_id", "split", "kind"]:
            raise ValueError("Expected sample_id, split and kind columns")
        for sid, split, kind in reader:
            if sid in seen or sid not in allowed:
                raise ValueError(f"Duplicate or non-training source: {sid}")
            seen.add(sid)
            if kind not in (*dpa.SIGN, "active", "null"):
                raise ValueError(f"Unknown augmentation: {kind}")
            expected = "train" if kind in dpa.SIGN else ipa.split(sid)
            if split != expected:
                raise ValueError(f"Bad split for {sid}, expected {expected}")
            rows.append((sid, split, kind))
    if not rows:
        raise ValueError("Empty augmentation manifest")
    return rows


def targets(shot, sid, kind, *, thresholds=None):
    """A pair is factual vs one target. Low and high are separate comparisons."""
    cameras = {"factual": shot.camera}
    if kind in dpa.SIGN:
        pair = dpa.construct(shot, kind)
        if pair is None:
            raise ValueError(f"{sid} failed the raw DPA gates")
        opposite, event = pair
        cameras["opposite"] = opposite.camera
        return cameras, {
            "event": [event.start, event.end],
            "prompts": dpa.prompts(kind),
            "pairs": [{"target": "opposite", "intensity": 1.0}],
        }

    active_path = ipa.ACTIVE_PATH if thresholds is None else thresholds["active_path_m"]
    if ipa.source_kind(shot, active_path=active_path) != kind:
        raise ValueError(f"{sid} failed the {kind} source gates")
    metadata = {"camera_text": f"caption_cam_clip/seq/{sid}.npy"}
    if kind == "null":
        # Store a single unchanged array. Labels vary at each training exposure.
        metadata["pairs"] = [
            {"target": "factual", "intensity": ipa.null_intensity(sid, 0)}
        ]
    else:
        variants = ipa.construct(shot, sid, kind=kind, thresholds=thresholds)
        if variants is None:
            raise ValueError(f"{sid} failed the raw IPA gates")
        metadata["pairs"] = []
        for name, (target, a, retry) in variants.items():
            cameras[name] = target.camera
            metadata["pairs"].append({"target": name, "intensity": a, "retry": retry})
    return cameras, metadata


def encode_prompts(output, download_root=None):
    """Optional shared bank of the twelve unpooled CLIP ViT-B/32 training prompts."""
    import clip

    texts = [pair[0] for label in dpa.SIGN for pair in dpa.prompts(label)]
    model, _ = clip.load(
        "ViT-B/32", device="cpu", jit=False, download_root=download_root
    )
    model.eval()
    tokens = clip.tokenize(texts, truncate=False)
    token_by_text = dict(zip(texts, tokens, strict=True))
    for label in dpa.SIGN:
        for factual, opposite in dpa.prompts(label):
            left, right = token_by_text[factual], token_by_text[opposite]
            changed = (left != right).nonzero().flatten()
            if len(changed) != 1 or int(changed[0]) >= int(left.argmax()):
                raise ValueError(
                    "DPA templates must differ in exactly one non-special token"
                )
    x = model.token_embedding(tokens) + model.positional_embedding
    x = model.transformer(x.transpose(0, 1)).transpose(0, 1)
    x = model.ln_final(x).float()
    bank = {}
    for text, row, seq in zip(texts, tokens, x, strict=True):
        length = int(row.argmax()) + 1  # through EOT
        bank[text] = seq[:length].numpy()
    np.savez(output / "prompts.npz", **bank)


@torch.inference_mode()
def build(rows, data, output, ae, *, clip_text=False, thresholds=None):
    """Keep incomplete results out of the requested directory."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / "pairs"
        staging.mkdir()
        counts = _write(rows, data, staging, ae, clip_text, thresholds=thresholds)
        staging.rename(output)
    return counts


def _write(rows, data, output, ae, clip_text, *, thresholds=None):
    if clip_text:
        encode_prompts(output)
    counts = Counter()
    for split in ("train", "dev"):
        chosen = [(sid, kind) for sid, group, kind in rows if group == split]
        if not chosen:
            continue
        dest = output / split
        dest.mkdir()
        with (dest / "index.jsonl").open("x") as index:
            for sid, kind in chosen:
                shot = load_shot(data, sid, ae)
                cameras, metadata = targets(shot, sid, kind, thresholds=thresholds)
                names = list(cameras)
                h = shot.human.expand(len(names), -1, -1)
                _, z = ae.encode_joint(h, torch.stack(list(cameras.values())))
                if not z.isfinite().all():
                    raise ValueError(f"Non-finite camera latent for {sid}")
                arrays = {name: camera.numpy() for name, camera in cameras.items()}
                arrays.update(
                    {
                        name + "_z": code.numpy()
                        for name, code in zip(names, z, strict=True)
                    }
                )
                np.savez(dest / f"{sid}.npz", **arrays)
                record = {
                    "sample_id": sid,
                    "kind": kind,
                    "frames": len(shot.human),
                    **metadata,
                }
                index.write(json.dumps(record, allow_nan=False) + "\n")
                counts[f"{split}/{kind}"] += 1
                if sum(counts.values()) % 1000 == 0:
                    print(f"Wrote {sum(counts.values()):,} sources", flush=True)
    return dict(counts)
