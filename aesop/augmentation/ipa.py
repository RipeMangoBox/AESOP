"""Intensity-paired augmentation. Distances are metres, derivatives are per frame."""

import hashlib
import math

import torch
import torch.nn.functional as F

# Pilot thresholds calibrated on the 1,000-clip training subset (see calibrate.py).
ACTIVE_PATH = 0.41178110241889954
MAX_DISTANCE = 12.771608352661133
DYNAMICS = {
    "speed_p95_mpf": 0.14158347249031067,
    "acceleration_p95_mpf2": 0.03498760983347893,
    "jerk_p95_mpf3": 0.013146373443305492,
}
BASE_SEED = 17
FPS = 30.0
LOWPASS_WINDOW = 11
LOWPASS_KERNEL = (
    torch.tensor((1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1), dtype=torch.float32) / 36.0
)
SCALE_BINS = (
    (0.00, 0.25, 0.05),
    (0.25, 0.50, 0.10),
    (0.50, 0.75, 0.15),
    (0.75, 1.00, 0.20),
    (1.00, 1.25, 0.20),
    (1.25, 1.50, 0.15),
    (1.50, 1.75, 0.10),
    (1.75, 2.00, 0.05),
)


def _unit_hash(*parts: object) -> float:
    payload = ":".join(map(str, parts)).encode("utf-8")
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return (integer + 0.5) / float(1 << 64)


def stateless_scale(
    sample_id: str,
    side: str,
    variant_id: int,
    *,
    base_seed: int = BASE_SEED,
    retry: int = 0,
) -> tuple[int, float]:
    """Draw one continuous low/high scale without runtime RNG state."""
    if side not in {"low", "high"}:
        raise ValueError("scale side must be low or high")
    indices = range(4) if side == "low" else range(4, 8)
    weights = [SCALE_BINS[index][2] for index in indices]
    total = sum(weights)
    draw = _unit_hash(base_seed, sample_id, side, variant_id, "bin") * total
    cumulative = 0.0
    selected = -1
    for index, weight in zip(indices, weights, strict=True):
        cumulative += weight
        if draw < cumulative:
            selected = index
            break
    if selected < 0:
        selected = list(indices)[-1]
    low, high, _weight = SCALE_BINS[selected]
    within = _unit_hash(base_seed, sample_id, selected, variant_id, retry, "within")
    value = low + within * (high - low)
    if selected == 4 and value <= 1.0:
        value = math.nextafter(1.0, 2.0)
    if not 0.0 <= value <= 2.0 or value == 1.0:
        raise RuntimeError("stateless scale left its bin")
    return selected, value


def lowpass_center(center: torch.Tensor) -> torch.Tensor:
    if center.ndim != 2 or center.shape[1] != 3:
        raise ValueError("Camera center must be [T,3]")
    if len(center) < LOWPASS_WINDOW:
        return center.float().clone()
    value = center.float().T[None]
    padding = LOWPASS_WINDOW // 2
    padded = F.pad(value, (padding, padding), mode="reflect")
    kernel = LOWPASS_KERNEL.to(value)[None, None].expand(3, 1, -1)
    return F.conv1d(padded, kernel, groups=3)[0].T


def scaled_center(center: torch.Tensor, scale: float) -> torch.Tensor:
    if not 0.0 <= scale <= 2.0:
        raise ValueError("Intensity is outside [0,2]")
    if scale == 1.0:
        return center.float().clone()
    smooth = lowpass_center(center)
    residual = center.float() - smooth
    return (
        center[:1].float()
        + scale * (smooth - smooth[:1])
        + min(scale, 1.0) * (residual - residual[:1])
    )


def path_span(center: torch.Tensor) -> tuple[float, float]:
    smooth = lowpass_center(center)
    path = float(torch.linalg.vector_norm(torch.diff(smooth, dim=0), dim=-1).sum())
    span = float(torch.linalg.vector_norm(smooth - smooth[:1], dim=-1).max())
    return path, span


def motion_rates(center: torch.Tensor) -> dict[str, float]:
    smooth = lowpass_center(center)
    velocity = torch.diff(smooth, dim=0)
    acceleration = torch.diff(velocity, dim=0)
    jerk = torch.diff(acceleration, dim=0)
    duration = max((len(center) - 1) / FPS, 1.0 / FPS)

    def p95(diff):
        return float(torch.quantile(diff.norm(dim=-1), 0.95)) if len(diff) else 0.0

    path = float(velocity.norm(dim=-1).sum())
    return {
        "path_m": path,
        "path_rate_mps": path / duration,
        "speed_p95_mpf": p95(velocity),
        "acceleration_p95_mpf2": p95(acceleration),
        "jerk_p95_mpf3": p95(jerk),
    }


def visibility(shot):
    visible = shot.project()[2]
    return (
        float(visible.any(-1).float().mean()),
        float((visible.float().mean(-1) < 0.5).float().mean()),
    )


def source_statistics(shot):
    """Metrics of the original clip, also used for pilot calibration."""
    distance = (shot.center - shot.root).norm(dim=-1)
    smooth = lowpass_center(shot.center)
    steps = smooth.diff(dim=0).norm(dim=-1)
    path = float(steps.sum())
    return {
        **motion_rates(shot.center),
        "span_m": float((smooth - smooth[0]).norm(dim=-1).max()),
        "max_step_path_fraction": float(steps.max()) / max(path, 1e-8)
        if len(steps)
        else 0.0,
        "visibility": visibility(shot)[0],
        "distance_min_m": float(distance.min()),
        "distance_max_m": float(distance.max()),
        "duration_sec": (len(shot.center) - 1) / FPS,
    }


def classify_source(stats, active_path=ACTIVE_PATH):
    if (
        stats["duration_sec"] < 1
        or stats["visibility"] < 0.80
        or stats["distance_min_m"] < 0.25
    ):
        return None
    if stats["path_m"] <= 0.10:
        return "null"
    if (
        stats["path_m"] >= active_path
        and stats["span_m"] >= 0.15
        and stats["max_step_path_fraction"] <= 0.20
    ):
        return "active"
    return None


def source_kind(shot, active_path=ACTIVE_PATH):
    if (
        len(shot.center) - 1 < FPS
        or (shot.center - shot.root).norm(dim=-1).min() < 0.25
    ):
        return None
    if visibility(shot)[0] < 0.80:
        return None
    smooth = lowpass_center(shot.center)
    steps = smooth.diff(dim=0).norm(dim=-1)
    path = float(steps.sum())
    if path <= 0.10:
        return "null"
    if (
        path >= active_path
        and float((smooth - smooth[0]).norm(dim=-1).max()) >= 0.15
        and float(steps.max()) / path <= 0.20
    ):
        return "active"
    return None


def target_reason(source, target, scale, path, framing, *, thresholds=None):
    actual = motion_rates(target.center)
    ratio = actual["path_m"] / path
    duration = (len(source.center) - 1) / FPS
    speed_ratio = actual["path_rate_mps"] / (path / duration)
    if abs(ratio - scale) > 0.08:
        return "path_ratio"
    if abs(ratio - speed_ratio) > 0.03:
        return "path_speed_ratio"
    if scale >= 0.25:
        a, b = (s.center.diff(dim=0).reshape(-1) for s in (source, target))
        if F.cosine_similarity(a, b, dim=0) < 0.90:
            return "direction_cosine"
    dynamics = DYNAMICS if thresholds is None else {k: thresholds[k] for k in DYNAMICS}
    max_distance = MAX_DISTANCE if thresholds is None else thresholds["distance_max_m"]
    for name, limit in dynamics.items():
        if actual[name] > limit:
            return name
    distance = (target.center - target.root).norm(dim=-1)
    if distance.min() < 0.25:
        return "distance_min"
    if distance.max() > max_distance:
        return "distance_max"
    visible, severe = visibility(target)
    if visible < framing[0] - 0.05:
        return "visibility_drop"
    if severe > framing[1] + 0.03:
        return "severe_outscreen"
    return None


def valid_target(source, target, scale, path, framing, *, thresholds=None):
    return target_reason(source, target, scale, path, framing, thresholds=thresholds) is None


def construct(
    shot, sid, reconstruct=None, *, kind=None, thresholds=None, diagnostics=None
):
    """Return both active variants, or the unchanged null target."""
    active_path = ACTIVE_PATH if thresholds is None else thresholds["active_path_m"]
    if kind is None:
        kind = source_kind(shot, active_path=active_path)
    if kind == "null":
        return {"null": (shot, null_intensity(sid, 0), 0)}
    if kind != "active":
        if diagnostics is not None:
            diagnostics["reason"] = "source_gate"
        return None
    path, _ = path_span(shot.center)
    framing = visibility(shot)
    variants = {}
    for i, side in enumerate(("low", "high")):
        reasons = []
        for retry in range(8):
            _, a = stateless_scale(sid, side, i, retry=retry)
            if abs(a - 1) * path < 0.15:
                reasons.append("path_gap")
                continue
            target = shot.translated(scaled_center(shot.center, a))
            reason = target_reason(
                shot, target, a, path, framing, thresholds=thresholds
            )
            if reason is None:
                variants[side] = (target, a, retry)
                break
            reasons.append(reason)
        else:
            if diagnostics is not None:
                diagnostics.update(reason=f"raw_{side}_exhausted", retries=reasons)
            return None
    if reconstruct is not None:
        decoded = reconstruct([shot] + [t for t, _, _ in variants.values()])
        reference = max(path_span(decoded[0].center)[0], 1e-8)
        errors = {
            side: abs(path_span(rec.center)[0] / reference - scale)
            for (side, (_, scale, _)), rec in zip(
                variants.items(), decoded[1:], strict=True
            )
        }
        if diagnostics is not None:
            diagnostics["decoded_path_errors"] = errors
        failed = [side for side, error in errors.items() if error > 0.15]
        if failed:
            if diagnostics is not None:
                diagnostics["reason"] = (
                    "decoded_" + "_and_".join(failed) + "_path_ratio"
                )
            return None
    return variants


def null_intensity(sid, occurrence):
    """A null pair uses 1 and this alternating label on the very same camera."""
    if occurrence < 0:
        raise ValueError("Occurrence must be nonnegative")
    side = ("low", "high")[occurrence % 2]
    return stateless_scale(sid, side, occurrence + 20_000)[1]


def rank(salt, sid):
    return hashlib.sha256(f"{salt}:{sid}".encode()).hexdigest()


def split(sid):
    # The video identifier itself may contain underscores.
    video = sid.rsplit("_", 3)[0]
    return "dev" if int(rank("cts-dev-v1", video)[:16], 16) % 9 == 0 else "train"
