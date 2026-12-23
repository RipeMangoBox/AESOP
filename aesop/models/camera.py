"""Human-conditioned camera flow with continuous translation control."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .human import timestep_embedding

HUMAN_DIM = 128
CAMERA_DIM = 64
LATENT_FRAMES = 75
TEXT_THEN_HUMAN = "camera_text_then_human_context"
SUPPORTED_CROSS_ATTENTION_ORDERS = {TEXT_THEN_HUMAN}


class CameraFlowBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        ff_mult: int,
        dropout: float,
        cross_attention_order: str = TEXT_THEN_HUMAN,
    ) -> None:
        super().__init__()
        if cross_attention_order not in SUPPORTED_CROSS_ATTENTION_ORDERS:
            raise ValueError(f"unsupported Camera cross-attention order: {cross_attention_order}")
        self.cross_attention_order = cross_attention_order
        self.self_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.text_norm = nn.LayerNorm(width)
        self.human_norm = nn.LayerNorm(width)
        self.ff_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.self_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.text_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.human_attention = nn.MultiheadAttention(
            width, heads, dropout=dropout, batch_first=True
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(width, width * ff_mult),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(width * ff_mult, width),
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)
        nn.init.zeros_(self.human_attention.out_proj.weight)
        nn.init.zeros_(self.human_attention.out_proj.bias)

    def forward(
        self,
        camera: torch.Tensor,
        camera_text: torch.Tensor,
        human_context: torch.Tensor,
        time_condition: torch.Tensor,
        motion_padding: torch.Tensor,
        text_padding: torch.Tensor,
        human_padding: torch.Tensor,
    ) -> torch.Tensor:
        self_shift, self_scale, self_gate, ff_shift, ff_scale, ff_gate = self.modulation(
            time_condition
        ).chunk(6, dim=-1)
        normalized = self.self_norm(camera)
        normalized = normalized * (1.0 + self_scale[:, None]) + self_shift[:, None]
        camera = (
            camera
            + self_gate[:, None]
            * self.self_attention(
                normalized,
                normalized,
                normalized,
                key_padding_mask=motion_padding,
                need_weights=False,
            )[0]
        )
        camera = (
            camera
            + self.text_attention(
                self.text_norm(camera),
                camera_text,
                camera_text,
                key_padding_mask=text_padding,
                need_weights=False,
            )[0]
        )
        camera = (
            camera
            + self.human_attention(
                self.human_norm(camera),
                human_context,
                human_context,
                key_padding_mask=human_padding,
                need_weights=False,
            )[0]
        )
        normalized = self.ff_norm(camera)
        normalized = normalized * (1.0 + ff_scale[:, None]) + ff_shift[:, None]
        camera = camera + ff_gate[:, None] * self.feed_forward(normalized)
        return camera.masked_fill(motion_padding[..., None], 0.0)


class CameraConditionedFlow(nn.Module):
    is_causal = False

    def __init__(self, config: dict[str, Any], *, camera_dim: int = CAMERA_DIM) -> None:
        super().__init__()
        assert self.is_causal is False
        self.camera_dim = camera_dim
        width = int(config["width"])
        heads = int(config["heads"])
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.text_dim = int(config["text_dim"])
        self.camera_text_drop_prob = float(config["camera_text_drop_prob"])
        self.human_context_drop_prob = float(config["human_context_drop_prob"])
        self.gradient_checkpointing = bool(config["gradient_checkpointing"])
        self.cross_attention_order = str(config.get("cross_attention_order", TEXT_THEN_HUMAN))
        if self.cross_attention_order not in SUPPORTED_CROSS_ATTENTION_ORDERS:
            raise ValueError(
                f"unsupported Camera cross-attention order: {self.cross_attention_order}"
            )

        self.camera_input = nn.Linear(self.camera_dim, width)
        self.camera_position = nn.Parameter(torch.zeros(1, LATENT_FRAMES, width))
        self.text_input = nn.Sequential(
            nn.LayerNorm(self.text_dim), nn.Linear(self.text_dim, width)
        )
        self.human_input = nn.Sequential(nn.LayerNorm(HUMAN_DIM), nn.Linear(HUMAN_DIM, width))
        self.null_text = nn.Parameter(torch.zeros(1, 1, width))
        self.null_human = nn.Parameter(torch.zeros(1, 1, width))
        self.time_mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width)
        )
        self.blocks = nn.ModuleList(
            CameraFlowBlock(
                width,
                heads,
                int(config["ff_mult"]),
                float(config["dropout"]),
                self.cross_attention_order,
            )
            for _ in range(int(config["layers"]))
        )
        self.output_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, self.camera_dim)
        nn.init.normal_(self.camera_position, std=0.02)
        nn.init.normal_(self.null_text, std=0.02)
        nn.init.normal_(self.null_human, std=0.02)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def _assert_inputs(
        self,
        camera: torch.Tensor,
        camera_text: torch.Tensor,
        human_context: torch.Tensor,
        valid: torch.Tensor,
        camera_text_valid: torch.Tensor,
        sigma: torch.Tensor,
    ) -> None:
        if camera.ndim != 3 or camera.shape[1:] != (self.camera_dim, LATENT_FRAMES):
            raise ValueError(
                f"expected Camera [B,{self.camera_dim},75], got {tuple(camera.shape)}"
            )
        if human_context.shape != (camera.shape[0], HUMAN_DIM, LATENT_FRAMES):
            raise ValueError("Human context shape mismatch")
        if camera_text.ndim != 3 or camera_text.shape[0] != camera.shape[0]:
            raise ValueError("Camera text shape mismatch")
        if camera_text.shape[2] != self.text_dim:
            raise ValueError("Camera text dimension mismatch")
        if valid.shape != (camera.shape[0], LATENT_FRAMES):
            raise ValueError("valid mask shape mismatch")
        if camera_text_valid.shape != camera_text.shape[:2]:
            raise ValueError("Camera text mask shape mismatch")
        if not camera_text_valid.any(dim=1).all():
            raise ValueError("each Camera text row must contain a valid token")
        if sigma.shape != (camera.shape[0],):
            raise ValueError("sigma shape mismatch")

    @staticmethod
    def _drop_rows(batch: int, probability: float, device: torch.device) -> torch.Tensor:
        if probability <= 0.0:
            return torch.zeros(batch, dtype=torch.bool, device=device)
        return torch.rand(batch, device=device) < probability

    def _conditions(
        self,
        camera_text: torch.Tensor,
        camera_text_valid: torch.Tensor,
        human_context: torch.Tensor,
        camera_text_drop_mask: torch.Tensor | None,
        *,
        force_camera_text_unconditional: bool,
        force_human_context_unconditional: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = camera_text.shape[0]
        text = self.text_input(camera_text.float())
        text_valid = camera_text_valid.bool().clone()
        human = self.human_input(human_context.transpose(1, 2).float())

        if camera_text_drop_mask is not None:
            if force_camera_text_unconditional:
                raise ValueError(
                    "explicit Camera text drop mask conflicts with forced unconditional"
                )
            if (
                camera_text_drop_mask.shape != (batch,)
                or camera_text_drop_mask.dtype != torch.bool
            ):
                raise ValueError("Camera text drop mask must be bool [B]")
            text_drop = camera_text_drop_mask.to(camera_text.device)
        else:
            text_drop = (
                torch.ones(batch, dtype=torch.bool, device=camera_text.device)
                if force_camera_text_unconditional
                else self._drop_rows(
                    batch,
                    self.camera_text_drop_prob if self.training else 0.0,
                    camera_text.device,
                )
            )
        human_drop = (
            torch.ones(batch, dtype=torch.bool, device=camera_text.device)
            if force_human_context_unconditional
            else self._drop_rows(
                batch,
                self.human_context_drop_prob if self.training else 0.0,
                camera_text.device,
            )
        )
        if text_drop.any():
            text = text.clone()
            text[text_drop] = 0.0
            text[text_drop, 0] = self.null_text[0, 0].to(text.dtype)
            text_valid[text_drop] = False
            text_valid[text_drop, 0] = True
        if human_drop.any():
            human = human.clone()
            human[human_drop] = self.null_human.to(human.dtype)
        return text, text_valid, human


class CTSCameraConditionedFlow(CameraConditionedFlow):
    def __init__(self, config: dict[str, Any], camera_dim: int = CAMERA_DIM) -> None:
        super().__init__(config, camera_dim=camera_dim)
        width = int(config["width"])
        self.scale_mlp = nn.Sequential(
            nn.Linear(2, 64, bias=False),
            nn.SiLU(),
            nn.Linear(64, width, bias=False),
        )
        nn.init.zeros_(self.scale_mlp[2].weight)

    def scale_embedding(self, translation_scale: torch.Tensor) -> torch.Tensor:
        if translation_scale.ndim != 1:
            raise ValueError("translation_scale must be [B]")
        if not bool(torch.isfinite(translation_scale).all()):
            raise ValueError("translation_scale is nonfinite")
        if bool(((translation_scale < 0.0) | (translation_scale > 2.0)).any()):
            raise ValueError("translation_scale is outside [0,2]")
        delta = translation_scale.float() - 1.0
        features = torch.stack((delta, delta.square()), dim=-1)
        return self.scale_mlp(features)

    def forward(
        self,
        camera: torch.Tensor,
        camera_text: torch.Tensor,
        human_context: torch.Tensor,
        valid: torch.Tensor,
        camera_text_valid: torch.Tensor,
        sigma: torch.Tensor,
        *,
        translation_scale: torch.Tensor,
        force_camera_text_unconditional: bool = False,
        force_human_context_unconditional: bool = False,
        camera_text_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._assert_inputs(
            camera,
            camera_text,
            human_context,
            valid,
            camera_text_valid,
            sigma,
        )
        if translation_scale.shape != (camera.shape[0],):
            raise ValueError("translation_scale shape differs from Camera batch")
        camera_tokens = self.camera_input(camera.transpose(1, 2).float())
        camera_tokens = camera_tokens + self.camera_position
        camera_padding = ~valid.bool()
        text_tokens, conditioned_valid, human_tokens = self._conditions(
            camera_text,
            camera_text_valid,
            human_context,
            camera_text_drop_mask,
            force_camera_text_unconditional=force_camera_text_unconditional,
            force_human_context_unconditional=force_human_context_unconditional,
        )
        text_padding = ~conditioned_valid
        time_condition = self.time_mlp(timestep_embedding(sigma, camera_tokens.shape[-1]))
        time_condition = time_condition + self.scale_embedding(translation_scale)
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                camera_tokens = checkpoint(
                    block,
                    camera_tokens,
                    text_tokens,
                    human_tokens,
                    time_condition,
                    camera_padding,
                    text_padding,
                    camera_padding,
                    use_reentrant=False,
                )
            else:
                camera_tokens = block(
                    camera_tokens,
                    text_tokens,
                    human_tokens,
                    time_condition,
                    camera_padding,
                    text_padding,
                    camera_padding,
                )
        velocity = self.output(self.output_norm(camera_tokens)).transpose(1, 2)
        return velocity.masked_fill(~valid[:, None], 0.0)
