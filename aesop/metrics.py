"""Aggregate AESOP evaluation metrics."""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

TASKS = ("ae", "given", "joint")


def prdc(generated, reference):
    scores = []
    for g, r in zip(generated.chunk(5), reference.chunk(5)):
        r, g = r.double().numpy(), g.double().numpy()
        dr = np.partition(cdist(r, r), 3, axis=1)[:, 3]
        dg = np.partition(cdist(g, g), 3, axis=1)[:, 3]
        distances = cdist(r, g)
        inside = distances < dr[:, None]
        scores.append(
            (
                inside.any(0).mean(),
                (distances < dg[None, :]).any(1).mean(),
                inside.sum(0).mean() / 3,
                inside.any(1).mean(),
            )
        )
    return dict(
        zip(("Precision", "Recall", "Density", "Coverage"), np.mean(scores, axis=0).tolist())
    )


def frechet(generated, reference):
    def moments(t):
        x = t.double()
        return x.mean(0), torch.cov(x.T)

    m1, s1 = moments(reference)
    m2, s2 = moments(generated)
    cross = torch.linalg.eigvals(s1 @ s2).sqrt().real.sum()
    return float((m1 - m2).square().sum() + s1.trace() + s2.trace() - 2 * cross)


def similarity(generated, text):
    return max(0.0, float(torch.cosine_similarity(generated, text).mean() * 100))


def caption_f1(pred, target):
    index = 27 * target.long() + pred.long()
    counts = torch.bincount(index, minlength=27**2).reshape(27, 27).double()
    support = counts.sum(1)
    class_f1 = 2 * counts.diag() / (support + counts.sum(0)).clamp_min(1)
    return float((support * class_f1).sum() / support.sum())


def summarize(folder):
    batches = [
        torch.load(p, map_location="cpu", weights_only=True, mmap=True)
        for p in sorted(Path(folder).glob("*.pt"), key=lambda p: int(p.stem))
    ]
    ids = [sid for b in batches for sid in b["ids"]]
    frames = sum(sum(b["lengths"]) for b in batches)
    if len(ids) < 20 or len(set(ids)) != len(ids):
        raise ValueError("Insufficient or duplicate samples")

    def cat(key, task=None):
        result = torch.cat([b[key] if task is None else b[task][key] for b in batches])
        if not torch.isfinite(result).all():
            raise ValueError(f"Non-finite {task} {key}")
        return result

    results = {}
    for task in TASKS:
        c, r = cat("camera", task), cat("cref")
        proj = cat("projection", task)
        if len(proj) != frames or len(c) != len(ids):
            raise ValueError("Embedding or projection count mismatch")
        visible = (proj.reshape(-1, 9, 2).abs() <= 1).all(-1).any(-1)
        values = {
            "FDC": frechet(c, r),
            "CLaTr": similarity(c, cat("ctext")),
            "F1": caption_f1(cat("pred", task), cat("target", task)),
            "Recall_C": prdc(c, r)["Recall"],
            "r_FPD": frechet(proj, cat("proj")),
            "Out": 100 * float((~visible).double().mean()),
            "Rot": float(cat("Rot", task).double().mean()),
        }
        if task != "joint":
            values["ADE"] = float(cat("ADE", task).double().mean())
        if task != "given":
            h = cat("human", task)
            values.update(FD_TMR=frechet(h, cat("href")), TMR=similarity(h, cat("htext")))
            if task == "joint":
                values.update(prdc(h, cat("href")))
        results[task] = values
    return {"samples": len(ids), "frames": frames, "results": results}
