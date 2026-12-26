"""End-to-end DPA and IPA source mining from public training inputs."""

import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch

from . import dpa, ipa
from .calibrate import calibrate
from .geometry import load_shot
from .screen import load_ae, reconstruct

_DATA = None
_AE = None


def _init_worker(data, weights):
    global _DATA, _AE
    torch.set_num_threads(1)
    _DATA = Path(data)
    _AE = load_ae(weights)


@torch.inference_mode()
def _scan_row(task):
    sid, label, mse_gate, active_path = task
    shot = load_shot(_DATA, sid, _AE)
    ok = (
        label is not None
        and dpa.construct(
            shot, label, partial(reconstruct, ae=_AE), mse_gate=mse_gate
        )
        is not None
    )
    return (
        sid,
        len(shot.camera),
        label if ok else None,
        None if ok else ipa.source_kind(shot, active_path=active_path),
    )


@torch.inference_mode()
def _verify_active(task):
    sid, thresholds = task
    shot = load_shot(_DATA, sid, _AE)
    ok = (
        ipa.construct(
            shot,
            sid,
            partial(reconstruct, ae=_AE),
            kind="active",
            thresholds=thresholds,
        )
        is not None
    )
    return sid, ok


def _map_tasks(pool, fn, tasks, message, *, chunksize=32):
    started = time.monotonic()
    iterator = (
        map(fn, tasks) if pool is None else pool.map(fn, tasks, chunksize=chunksize)
    )
    for i, row in enumerate(iterator, 1):
        if i % 4000 == 0 or i == len(tasks):
            print(
                f"{message}: {i:,}/{len(tasks):,} ({time.monotonic() - started:.0f}s)",
                flush=True,
            )
        yield row


def _run(pool, ids, labels, calibration):
    mse_gate = calibration["dpa_mse"]["threshold"]
    thresholds = calibration["ipa"]
    active_path = thresholds["active_path_m"]

    direction, active, null = [], [], []
    tasks = [(sid, labels.get(sid), mse_gate, active_path) for sid in ids]
    for sid, frames, label, kind in _map_tasks(pool, _scan_row, tasks, "Scan"):
        if label is not None:
            direction.append((frames, sid, label))
        elif kind == "active":
            active.append(sid)
        elif kind == "null":
            null.append(sid)

    direction.sort(key=lambda row: row[0])
    rows = [(sid, "train", label) for _, sid, label in direction]

    active.sort(key=lambda sid: ipa.rank("cts-active-v1", sid))
    candidates = active[:36000]
    accepted = [
        sid
        for sid, ok in _map_tasks(
            pool,
            _verify_active,
            [(sid, thresholds) for sid in candidates],
            "Screen active",
        )
        if ok
    ]

    for kind, population, salt, train_quota, dev_quota in (
        ("active", accepted, "cts-final-v1", 8000, 1000),
        ("null", null, "cts-null-v1", 2000, 500),
    ):
        ordered = sorted(population, key=lambda sid: ipa.rank(salt, sid))
        for split_name, quota in (("train", train_quota), ("dev", dev_quota)):
            selected = [sid for sid in ordered if ipa.split(sid) == split_name][:quota]
            if len(selected) < quota:
                raise ValueError(
                    f"Insufficient {kind} {split_name} sources ({len(selected)} of {quota})"
                )
            rows.extend((sid, split_name, kind) for sid in selected)

    counts = Counter(f"{split_name}/{kind}" for _, split_name, kind in rows)
    return rows, {"calibration": calibration, "selected": dict(counts)}


def mine(ids, data, captions, weights, *, workers=1, calibration=None):
    """Calibrate thresholds (or reuse provided ones), scan sources, and return rows."""
    if calibration is None:
        calibration = calibrate(ids, data, captions, weights, workers=workers)
    elif "dpa_mse" not in calibration or "ipa" not in calibration:
        raise ValueError("Calibration must include both ipa and dpa_mse entries")
    labels = dpa.caption_labels(captions, ids)
    if workers == 1:
        _init_worker(data, weights)
        return _run(None, ids, labels, calibration)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(data, weights),
    ) as pool:
        return _run(pool, ids, labels, calibration)
