"""Inference on packed PulpMotion features. One frame mask per clip."""

import itertools
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .models.autoencoder import Autoencoder
from .models.camera import CTSCameraConditionedFlow
from .models.human import ViMoGenLightFlow
from .models.latent import (
    denormalize_latent,
    latent_valid_mask,
    normalize_latent,
    validate_stats,
)


def text_batch(tokens, device, dim=512):
    if any(t.ndim != 2 or t.shape[1] != dim or len(t) == 0 for t in tokens):
        raise ValueError(f"Expected a nonempty [tokens,{dim}] feature sequence per clip")
    padded = pad_sequence(tokens, batch_first=True).float().to(device)
    valid = torch.arange(padded.size(1))[None] < torch.tensor([len(t) for t in tokens])[:, None]
    return padded, valid.to(device)


class AESOP:
    def __init__(self, weights, device="cuda"):
        data = torch.load(Path(weights), map_location="cpu", weights_only=True, mmap=True)
        self.device = torch.device(device)
        self.stats = validate_stats(data["stats"])
        ae = data["autoencoder"]
        self.ae = Autoencoder(
            *(ae[k] for k in ("human_mean", "human_std", "distance_mean", "distance_std"))
        )
        self.human = ViMoGenLightFlow(data["config"]["human"])
        self.camera = CTSCameraConditionedFlow(data["config"]["camera"])
        for name, model in (
            ("autoencoder", self.ae),
            ("human", self.human),
            ("camera", self.camera),
        ):
            model.load_state_dict(data[name], strict=True)
            model.to(self.device).eval().requires_grad_(False)
        if self.human.flow_shift != 5 or self.camera.is_causal or self.human.is_causal:
            raise ValueError("Incompatible final checkpoint")

    @torch.inference_mode()
    def reconstruct(self, human, camera):
        """Reconstruct a single unpadded pair of normalized feature sequences."""
        h, c = self.ae.encode_joint(human[None].to(self.device), camera[None].to(self.device))
        h, c = self.ae.decode_joint(h, c, len(human))
        return h[0], c[0]

    def encode_motion(self, motions, valid):
        raw = torch.zeros(len(motions), 192, 75, device=self.device)
        for i, motion in enumerate(motions):
            z = self.ae.encode_human(motion[None].float().to(self.device))[0]
            raw[i, :128, : len(z)] = z.T
        return normalize_latent(raw, valid, self.stats)[:, :128]

    @torch.inference_mode()
    def generate(
        self,
        lengths,
        camera_text,
        *,
        motions=None,
        human_text=None,
        intensity=1.0,
        seed=None,
    ):
        """Supply motions for given-human generation or text tokens for joint generation."""
        lengths = [int(n) for n in lengths]
        if not lengths or min(lengths) < 1 or max(lengths) > 300:
            raise ValueError("Valid clip lengths are 1 through 300 frames")
        if (motions is None) == (human_text is None):
            raise ValueError("Supply exactly one human condition")
        if len(camera_text) != len(lengths) or len(
            motions if motions is not None else human_text
        ) != len(lengths):
            raise ValueError("One pair of conditions is required for each length")
        if not 0 <= intensity <= 2:
            raise ValueError("Intensity must lie in [0,2]")
        valid = latent_valid_mask(torch.tensor(lengths)).to(self.device)
        if motions is not None:
            if [len(m) for m in motions] != lengths:
                raise ValueError("Human lengths differ from requested output lengths")
            human = self.encode_motion(motions, valid)
        else:
            text, text_valid = text_batch(human_text, self.device)
            if seed is not None:
                torch.manual_seed(seed)
            human = self.human.generate_human(text, valid, text_valid, steps=50, cfg_scale=1.0)
        tokens, token_mask = text_batch(camera_text, self.device)
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        noise = torch.randn((len(lengths), 64, 75), generator=generator)
        camera = noise.to(self.device).masked_fill(~valid[:, None], 0.0)
        scale = torch.full((len(lengths),), float(intensity), device=self.device)
        times = self.human.shifted_sigma(torch.linspace(1, 0, 51, device=self.device))
        for t, next_t in itertools.pairwise(times):
            args = (camera, tokens, human, valid, token_mask, t.expand(len(lengths)))
            v = self.camera(*args, translation_scale=scale)
            u = self.camera(
                *args,
                translation_scale=scale,
                force_camera_text_unconditional=True,
            )
            camera = (camera + (next_t - t) * (u + 1.5 * (v - u))).masked_fill(
                ~valid[:, None], 0.0
            )
        decoded = denormalize_latent(torch.cat((human, camera), 1), valid, self.stats)
        result = []
        for i, n in enumerate(lengths):
            z = decoded[i, :, : (n + 3) // 4].T[None]
            h, c = self.ae.decode_joint(z[..., :128], z[..., 128:], n)
            if not torch.isfinite(c).all() or not torch.isfinite(h).all():
                raise FloatingPointError("Non-finite decoded features")
            result.append((h[0], c[0]))
        return result
