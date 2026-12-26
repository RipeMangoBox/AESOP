"""Frozen AESOP autoencoder and target reconstruction."""

import torch

from ..models.autoencoder import Autoencoder
from .geometry import Shot


def load_ae(path):
    """Load the autoencoder from an AESOP checkpoint."""
    bundle = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    state = bundle.get("autoencoder", bundle)
    ae = Autoencoder(
        *(
            state[k]
            for k in ("human_mean", "human_std", "distance_mean", "distance_std")
        )
    )
    ae.load_state_dict(state, strict=True)
    return ae.requires_grad_(False).eval()


def reconstruct(shots, ae):
    """Use an exact-length batch with one shared human stream."""
    if any(not torch.equal(s.human, shots[0].human) for s in shots):
        raise ValueError("Paired inputs must preserve human motion")
    human = shots[0].human[None]
    camera = torch.stack([s.camera for s in shots])
    h = ae.encode_human(human)
    c = ae.camera_encoder(camera.transpose(1, 2)).transpose(1, 2)
    decoded_h, decoded_c = ae.decode_joint(
        h.expand(len(shots), -1, -1), c, camera.size(1)
    )
    if not torch.isfinite(decoded_h).all() or not torch.isfinite(decoded_c).all():
        raise ValueError("Non-finite reconstruction")
    if not torch.equal(decoded_h, decoded_h[:1].expand_as(decoded_h)):
        raise RuntimeError("Camera augmentation changed the human stream")
    return [Shot.from_features(decoded_h[0], dc, ae) for dc in decoded_c]
