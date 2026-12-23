"""Text-conditioned human flow."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

HUMAN_DIM = 128
LATENT_FRAMES = 75


def timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    if timestep.ndim != 1:
        raise ValueError("timestep must have shape [B]")
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=timestep.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    angles = timestep.float()[:, None] * frequencies[None]
    embedding = torch.cat((angles.cos(), angles.sin()), dim=1)
    if dim % 2:
        embedding = torch.nn.functional.pad(embedding, (0, 1))
    return embedding


class FlowTransformerBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        ff_mult: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.cross_norm = nn.LayerNorm(width)
        self.ff_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.self_attention = nn.MultiheadAttention(
            width,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attention = nn.MultiheadAttention(
            width,
            heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(width, width * ff_mult),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(width * ff_mult, width),
        )
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(width, width * 6),
        )
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self,
        motion: torch.Tensor,
        text: torch.Tensor,
        time_condition: torch.Tensor,
        motion_padding: torch.Tensor,
        text_padding: torch.Tensor,
    ) -> torch.Tensor:
        self_shift, self_scale, self_gate, ff_shift, ff_scale, ff_gate = self.modulation(
            time_condition
        ).chunk(6, dim=-1)
        normalized = self.self_norm(motion)
        normalized = normalized * (1.0 + self_scale[:, None]) + self_shift[:, None]
        attended = self.self_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=motion_padding,
            need_weights=False,
        )[0]
        motion = motion + self_gate[:, None] * attended
        normalized = self.cross_norm(motion)
        motion = (
            motion
            + self.cross_attention(
                normalized,
                text,
                text,
                key_padding_mask=text_padding,
                need_weights=False,
            )[0]
        )
        normalized = self.ff_norm(motion)
        normalized = normalized * (1.0 + ff_scale[:, None]) + ff_shift[:, None]
        motion = motion + ff_gate[:, None] * self.feed_forward(normalized)
        return motion.masked_fill(motion_padding[..., None], 0.0)


class ViMoGenLightFlow(nn.Module):
    is_causal = False
    architecture_name = "aesop_human_flow"

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        assert self.is_causal is False
        width = int(config["width"])
        heads = int(config["heads"])
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.text_dim = int(config["text_dim"])
        self.cond_drop_prob = float(config["cond_drop_prob"])
        self.flow_shift = float(config["flow_shift"])
        self.gradient_checkpointing = bool(config["gradient_checkpointing"])
        self.motion_input = nn.Linear(HUMAN_DIM, width)
        self.motion_position = nn.Parameter(torch.zeros(1, LATENT_FRAMES, width))
        self.text_input = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, width),
        )
        self.null_text = nn.Parameter(torch.zeros(1, 1, width))
        self.time_mlp = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.SiLU(),
            nn.Linear(width * 4, width),
        )
        self.blocks = nn.ModuleList(
            FlowTransformerBlock(
                width,
                heads,
                int(config["ff_mult"]),
                float(config["dropout"]),
            )
            for _ in range(int(config["layers"]))
        )
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, HUMAN_DIM)
        nn.init.normal_(self.motion_position, std=0.02)
        nn.init.normal_(self.null_text, std=0.02)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _assert_inputs(
        self,
        motion: torch.Tensor,
        text: torch.Tensor,
        valid: torch.Tensor,
        text_valid: torch.Tensor,
        sigma: torch.Tensor,
    ) -> None:
        if motion.ndim != 3 or motion.shape[1:] != (HUMAN_DIM, LATENT_FRAMES):
            raise ValueError(f"expected Human128 [B,128,75], got {tuple(motion.shape)}")
        if text.ndim != 3 or text.shape[0] != motion.shape[0] or text.shape[2] != self.text_dim:
            raise ValueError(f"expected text [B,L,{self.text_dim}], got {tuple(text.shape)}")
        if valid.shape != (motion.shape[0], LATENT_FRAMES):
            raise ValueError("valid mask shape mismatch")
        if text_valid.shape != text.shape[:2] or not text_valid.any(dim=1).all():
            raise ValueError("each text row must contain at least one valid token")
        if sigma.shape != (motion.shape[0],):
            raise ValueError("sigma shape mismatch")

    def _condition(
        self,
        text: torch.Tensor,
        text_valid: torch.Tensor,
        force_unconditional: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.text_input(text.float())
        if force_unconditional:
            dropped = torch.ones(text.shape[0], dtype=torch.bool, device=text.device)
        elif self.training and self.cond_drop_prob > 0:
            dropped = torch.rand(text.shape[0], device=text.device) < self.cond_drop_prob
        else:
            dropped = torch.zeros(text.shape[0], dtype=torch.bool, device=text.device)
        if dropped.any():
            projected = projected.clone()
            text_valid = text_valid.clone()
            projected[dropped] = 0.0
            projected[dropped, 0] = self.null_text[0, 0].to(projected.dtype)
            text_valid[dropped] = False
            text_valid[dropped, 0] = True
        return projected, text_valid

    def forward(
        self,
        motion: torch.Tensor,
        text: torch.Tensor,
        valid: torch.Tensor,
        text_valid: torch.Tensor,
        sigma: torch.Tensor,
        *,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        self._assert_inputs(motion, text, valid, text_valid, sigma)
        motion_tokens = self.motion_input(motion.transpose(1, 2).float())
        motion_tokens = motion_tokens + self.motion_position
        motion_padding = ~valid.bool()
        text_tokens, conditioned_valid = self._condition(
            text,
            text_valid.bool(),
            force_unconditional,
        )
        text_padding = ~conditioned_valid
        time_condition = self.time_mlp(timestep_embedding(sigma, motion_tokens.shape[-1]))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                motion_tokens = checkpoint(
                    block,
                    motion_tokens,
                    text_tokens,
                    time_condition,
                    motion_padding,
                    text_padding,
                    use_reentrant=False,
                )
            else:
                motion_tokens = block(
                    motion_tokens,
                    text_tokens,
                    time_condition,
                    motion_padding,
                    text_padding,
                )
        velocity = self.output(self.output_norm(motion_tokens)).transpose(1, 2)
        return velocity.masked_fill(~valid[:, None], 0.0)

    def shifted_sigma(self, uniform: torch.Tensor) -> torch.Tensor:
        shift = self.flow_shift
        return shift * uniform / (1.0 + (shift - 1.0) * uniform)

    def forward_loss(
        self,
        clean: torch.Tensor,
        text: torch.Tensor,
        valid: torch.Tensor,
        text_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch = clean.shape[0]
        uniform = torch.rand(batch, device=clean.device)
        sigma = self.shifted_sigma(uniform)
        noise = torch.randn_like(clean)
        noisy = (1.0 - sigma[:, None, None]) * clean + sigma[:, None, None] * noise
        target = noise - clean
        prediction = self(noisy, text, valid, text_valid, sigma)
        mask = valid[:, None].to(prediction.dtype)
        per_sample = ((prediction - target).square() * mask).sum((1, 2))
        per_sample = per_sample / (mask.sum((1, 2)) * HUMAN_DIM).clamp_min(1.0)
        loss = per_sample.mean()
        return loss, {
            "flow_loss": float(loss.detach()),
            "sigma_mean": float(sigma.mean().detach()),
            "sigma_std": float(sigma.std(unbiased=False).detach()),
        }

    @torch.no_grad()
    def generate_human(
        self,
        text: torch.Tensor,
        valid: torch.Tensor,
        text_valid: torch.Tensor,
        *,
        steps: int,
        cfg_scale: float,
    ) -> torch.Tensor:
        if steps < 1:
            raise ValueError("flow sampling steps must be positive")
        sample = torch.randn(
            text.shape[0],
            HUMAN_DIM,
            LATENT_FRAMES,
            device=text.device,
            dtype=torch.float32,
        ).masked_fill(~valid[:, None], 0.0)
        uniform = torch.linspace(1.0, 0.0, steps + 1, device=text.device)
        schedule = self.shifted_sigma(uniform)
        for index in range(steps):
            sigma = schedule[index].expand(text.shape[0])
            conditional = self(sample, text, valid, text_valid, sigma)
            if cfg_scale == 1.0:
                velocity = conditional
            else:
                unconditional = self(
                    sample,
                    text,
                    valid,
                    text_valid,
                    sigma,
                    force_unconditional=True,
                )
                velocity = unconditional + cfg_scale * (conditional - unconditional)
            sample = sample + (schedule[index + 1] - schedule[index]) * velocity
            sample = sample.masked_fill(~valid[:, None], 0.0)
        return sample
