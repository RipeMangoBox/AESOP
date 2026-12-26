"""Mine whole-shot Truck/Dolly events and construct opposite-direction targets."""

import re
import tarfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

WHOLE_SHOT = re.compile(
    r"(?:throughout|during) (?:the )?(?:entire )?(?:shot|duration)"
    r"|for (?:the )?entire (?:shot|duration)"
    r"|continuously during (?:the )?shot",
    re.IGNORECASE,
)
EVENT_PATTERNS = {
    "truck_left": re.compile(
        r"\bcamera\b[^.;,]{0,80}"
        r"(?:trucks?|trucking|moves? laterally|slides?) (?:to the )?left",
        re.IGNORECASE,
    ),
    "truck_right": re.compile(
        r"\bcamera\b[^.;,]{0,80}"
        r"(?:trucks?|trucking|moves? laterally|slides?) (?:to the )?right",
        re.IGNORECASE,
    ),
    "dolly_in": re.compile(
        r"\bcamera\b[^.;,]{0,80}(?:"
        r"push(?:es|ing)?[- ]?in|moves? closer|approach(?:es|ing)?"
        r"|doll(?:y|ies) in)",
        re.IGNORECASE,
    ),
    "dolly_out": re.compile(
        r"\bcamera\b[^.;,]{0,80}(?:"
        r"pull(?:s|ing)?[- ]?out|backs? away|moves? away"
        r"|doll(?:y|ies) out)",
        re.IGNORECASE,
    ),
    "zoom": re.compile(r"\bzooms?(?: in| out)?\b", re.IGNORECASE),
    "pan": re.compile(r"\bpans?(?: left| right)?\b", re.IGNORECASE),
    "tilt": re.compile(r"\btilts?(?: up| down)?\b", re.IGNORECASE),
    "orbit": re.compile(r"\b(?:orbits?|circles?)\b", re.IGNORECASE),
    "follow": re.compile(
        r"\b(?:follows?|tracks? the (?:person|subject|human))\b", re.IGNORECASE
    ),
    "pedestal": re.compile(r"\b(?:pedestals?|cranes?) (?:up|down)\b", re.IGNORECASE),
    "roll": re.compile(r"\brolls?\b", re.IGNORECASE),
}
SIGN = {"truck_left": -1, "truck_right": 1, "dolly_in": -1, "dolly_out": 1}
OPPOSITE = {
    "truck_left": "truck_right",
    "truck_right": "truck_left",
    "dolly_in": "dolly_out",
    "dolly_out": "dolly_in",
}
RECONSTRUCTION_MSE_GATE = 0.012286048382520676
TEMPLATES = ("Camera motion: {}.", "The camera will {}.", "Camera action: {}.")


def prompts(label):
    """Return training templates as (factual, opposite) pairs."""
    return [
        [template.format(key.replace("_", " ")) for key in (label, OPPOSITE[label])]
        for template in TEMPLATES
    ]


def parse_caption(text):
    text = " ".join(text.lower().replace("–", "-").replace("—", "-").split())
    if WHOLE_SHOT.search(text):
        events = [
            label for label, pattern in EVENT_PATTERNS.items() if pattern.search(text)
        ]
        if len(events) == 1 and events[0] in SIGN:
            return events[0]
    return None


def caption_labels(archive, ids, *, parser=parse_caption):
    """Read text only. Do not extract archive members or mine test clips."""
    remaining = set(ids)
    labels = {}
    seen = set()
    with tarfile.open(archive, "r|gz") as stream:
        for entry in stream:
            sid = Path(entry.name).stem
            if (
                not entry.isfile()
                or not entry.name.endswith(".txt")
                or sid not in remaining
                and sid not in seen
            ):
                continue
            if sid in seen:
                raise ValueError(f"Duplicate camera caption: {sid}")
            seen.add(sid)
            remaining.remove(sid)
            label = parser(stream.extractfile(entry).read().decode("utf-8"))
            if label:
                labels[sid] = label
    if remaining:
        raise ValueError(
            f"Missing {len(remaining)} camera captions, including {min(remaining)}"
        )
    return labels


@dataclass(frozen=True)
class Event:
    start: int
    end: int  # inclusive
    displacement: float
    second: bool


@lru_cache(maxsize=300)
def interval_indices(length):
    return torch.triu_indices(length, length, offset=44)


def rejection(reason, diagnostics):
    if diagnostics is not None:
        diagnostics["reason"] = reason


def find_event(value, sign, diagnostics=None):
    """Find the largest stable signed displacement among all spans of >=45 frames."""
    if len(value) < 45:
        return rejection("event_short", diagnostics)
    padded = F.pad(value[None, None], (2, 2), mode="replicate")
    smooth = F.avg_pool1d(padded, kernel_size=5, stride=1)[0, 0]
    diff = smooth.diff()
    start, end = interval_indices(len(value))
    path = F.pad(diff.abs().cumsum(0), (1, 0))
    agree = F.pad((sign * diff > 0).float().cumsum(0), (1, 0))
    net = sign * (smooth[end] - smooth[start])
    stability = (agree[end] - agree[start]) / (end - start)
    efficiency = net / (path[end] - path[start]).clamp_min(1e-8)
    positive = net > 0
    stable = positive & (stability >= 0.80)
    valid = stable & (efficiency >= 0.60)
    if not valid.any():
        reason = (
            "event_no_expected_direction"
            if not positive.any()
            else (
                "event_sign_stability" if not stable.any() else "event_path_efficiency"
            )
        )
        return rejection(reason, diagnostics)
    i = int(net.masked_fill(~valid, -1).argmax())
    a, b = int(start[i]), int(end[i])

    def additional_event(left, right):
        length = float(path[right] - path[left])
        return (
            length >= 0.20 and abs(float(smooth[right] - smooth[left])) / length >= 0.60
        )

    return Event(a, b, float(net[i]), additional_event(0, a) or additional_event(b, -1))


def coordinate(shot, axis):
    if axis is None:
        return (shot.center - shot.root).norm(dim=-1)
    return shot.center @ axis


def reflect(shot, axis, event):
    """Reflect the signed event coordinate, carrying its last offset to the tail."""
    q = coordinate(shot, axis)
    frames = torch.arange(len(q)).clamp(event.start, event.end)
    offset = 2 * (q[frames] - q[event.start])
    if axis is not None:
        center = shot.center - offset[:, None] * axis
    else:
        radius = q - offset
        if (radius <= 0.25).any():
            return None
        direction = (shot.center - shot.root) / q[:, None].clamp_min(1e-6)
        center = shot.root + radius[:, None] * direction
        center[: event.start + 1] = shot.center[: event.start + 1]
    if ((center - shot.root).norm(dim=-1) <= 0.25).any():
        return None
    return shot.translated(center)


def framing(shot):
    uv, usable, visible = shot.project()
    x, y = uv.unbind(-1)
    center = (x.nan_to_num(0.5).clamp(-4, 5) * usable).sum(-1) / usable.sum(
        -1
    ).clamp_min(1)
    height = y.masked_fill(~usable, -4).amax(-1) - y.masked_fill(~usable, 5).amin(-1)
    return center, height.clamp_min(0), visible


def effect(original, opposite, event, truck):
    """Visible effect, or zero if either member fails the framing checks."""
    x, h, v = framing(original)
    x2, h2, v2 = framing(opposite)
    if any(not mask.any(-1).all() or mask.float().mean() < 0.80 for mask in (v, v2)):
        return 0.0
    if v2.float().mean() < v.float().mean() - 0.05:
        return 0.0
    span = slice(event.start, event.end + 1)
    if not truck:
        return float((h2[span] / h[span].clamp_min(1e-4) - 1).abs().max()) / 0.12

    def azimuth(shot):
        p = (shot.center - shot.root)[span]
        return torch.atan2(p[:, 1], p[:, 0])

    delta = azimuth(original) - azimuth(opposite)
    degrees = torch.rad2deg(torch.atan2(delta.sin(), delta.cos()).abs())
    return max(float((x[span] - x2[span]).abs().max()) / 0.08, float(degrees.max()) / 6)


def response(shot, axis, event):
    q = coordinate(shot, axis)
    return float(q[event.end] - q[event.start])


def passes_reconstruction(
    pair, decoded, event, axis, sign, raw_effect, *, mse_gate=None, diagnostics=None
):
    limit = RECONSTRUCTION_MSE_GATE if mse_gate is None else mse_gate
    mse = float((decoded[1].camera - pair[1].camera).square().mean())
    if diagnostics is not None:
        diagnostics["mse"] = mse
    if mse > limit:
        rejection("decoded_mse", diagnostics)
        return False
    for name, raw, recon, direction in zip(
        ("factual", "opposite"), pair, decoded, (sign, -sign), strict=True
    ):
        reference = abs(response(raw, axis, event))
        ratio = direction * response(recon, axis, event) / max(reference, 1e-8)
        if ratio <= 0:
            rejection(f"decoded_{name}_wrong_sign", diagnostics)
            return False
        if not 0.70 <= ratio <= 1.30:
            rejection(f"decoded_{name}_response_ratio", diagnostics)
            return False
    score = effect(*decoded, event, axis is not None)
    if score < 1:
        rejection(
            "decoded_framing" if score == 0 else "decoded_visible_effect", diagnostics
        )
        return False
    if score / raw_effect < 0.70:
        rejection("decoded_effect_retention", diagnostics)
        return False
    return True


def construct(shot, label, reconstruct=None, *, mse_gate=None, diagnostics=None):
    """Return the validated opposite and event, or None for a rejected source."""
    truck = label.startswith("truck")
    sign = SIGN[label]
    axis = None
    if truck:
        window = max(1, min(8, len(shot.center) // 5))
        axis = shot.rotation[:window, :, 0].mean(0)
        axis[2] = 0
        if axis.norm() < 1e-6:
            return rejection("degenerate_axis", diagnostics)
        axis = axis / axis.norm()
    q = coordinate(shot, axis)
    event = find_event(q, sign, diagnostics)
    if event is None:
        return None
    if event.displacement < 0.20 or (
        not truck and event.displacement < 0.1 * float(q[event.start])
    ):
        return rejection("event_displacement", diagnostics)
    if event.second:
        return rejection("second_event", diagnostics)
    target = reflect(shot, axis, event)
    if target is None:
        return rejection("target_distance", diagnostics)
    a, b = shot.center - shot.root, target.center - shot.root
    if truck:
        if (a[:, 2] - b[:, 2]).abs().max() > 1e-5:
            return rejection("truck_vertical_leakage", diagnostics)
        if (
            (b.norm(dim=-1) - a.norm(dim=-1)).abs() / a.norm(dim=-1).clamp_min(0.25)
        ).max() > 0.10:
            return rejection("truck_radial_leakage", diagnostics)
    elif (
        torch.rad2deg(F.cosine_similarity(a, b, dim=-1).clamp(-1, 1).acos()).max()
        > 0.05
    ):
        return rejection("dolly_direction_leakage", diagnostics)
    ratio = abs(response(target, axis, event)) / max(
        abs(response(shot, axis, event)), 1e-8
    )
    score = effect(shot, target, event, truck)
    if not 0.80 <= ratio <= 1.25:
        return rejection("raw_response_ratio", diagnostics)
    if score < 1:
        return rejection("raw_framing_or_effect", diagnostics)
    if reconstruct is not None:
        pair = (shot, target)
        if not passes_reconstruction(
            pair,
            reconstruct(pair),
            event,
            axis,
            sign,
            score,
            mse_gate=mse_gate,
            diagnostics=diagnostics,
        ):
            return None
    return target, event
