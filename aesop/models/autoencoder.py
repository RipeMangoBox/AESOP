"""Asymmetric autoencoder with separate encoders and a conditioned decoder."""

import torch
from torch import nn

HUMAN_DIM, CAMERA_DIM = 199, 14
HUMAN_LATENT_DIM, CAMERA_LATENT_DIM = 128, 64
JOINT_LATENT_DIM, HIDDEN_DIM = 192, 256
DOWNSAMPLE = 4


def _encoder(input_dim: int, latent_dim: int, hidden_dim: int = HIDDEN_DIM) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv1d(
            hidden_dim,
            latent_dim,
            kernel_size=3,
            stride=DOWNSAMPLE,
            padding=1,
        ),
    )


def _decoder(latent_dim: int, output_dim: int, hidden_dim: int = HIDDEN_DIM) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose1d(
            latent_dim,
            hidden_dim,
            kernel_size=DOWNSAMPLE,
            stride=DOWNSAMPLE,
        ),
        nn.SiLU(),
        nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
    )


class Autoencoder(nn.Module):
    is_causal = False

    def __init__(self, human_mean, human_std, distance_mean, distance_std):
        super().__init__()
        if human_mean.shape != (HUMAN_DIM,) or human_std.shape != (HUMAN_DIM,):
            raise ValueError("Human normalization tensors must have shape [199]")
        if distance_mean.shape != (3,) or distance_std.shape != (3,):
            raise ValueError("Camera distance normalization tensors must have shape [3]")
        if not bool((human_std > 0).all() and (distance_std > 0).all()):
            raise ValueError("normalization std must be positive")
        self.register_buffer("human_mean", human_mean.float().clone())
        self.register_buffer("human_std", human_std.float().clone())
        self.register_buffer("distance_mean", distance_mean.float().clone())
        self.register_buffer("distance_std", distance_std.float().clone())

        self.human_encoder = _encoder(HUMAN_DIM, HUMAN_LATENT_DIM)
        self.human_decoder = _decoder(HUMAN_LATENT_DIM, HUMAN_DIM)
        self.camera_encoder = _encoder(CAMERA_DIM, CAMERA_LATENT_DIM)
        self.camera_decoder = _decoder(JOINT_LATENT_DIM, CAMERA_DIM)

    @staticmethod
    def _check_human(human: torch.Tensor) -> None:
        if human.ndim != 3 or human.shape[-1] != HUMAN_DIM:
            raise ValueError(f"expected Human [B,T,{HUMAN_DIM}], got {tuple(human.shape)}")

    @staticmethod
    def _check_camera(human: torch.Tensor, camera: torch.Tensor) -> None:
        if camera.ndim != 3 or camera.shape[-1] != CAMERA_DIM:
            raise ValueError(f"expected Camera [B,T,{CAMERA_DIM}], got {tuple(camera.shape)}")
        if human.shape[:2] != camera.shape[:2]:
            raise ValueError("Human and Camera batch/time shapes differ")

    def encode_human(self, human: torch.Tensor) -> torch.Tensor:
        self._check_human(human)
        return self.human_encoder(human.transpose(1, 2)).transpose(1, 2)

    @staticmethod
    def _decode(decoder: nn.Module, latent: torch.Tensor, target_len: int) -> torch.Tensor:
        return decoder(latent.transpose(1, 2)).transpose(1, 2)[:, :target_len]

    def decode_human(self, human_latent: torch.Tensor, target_len: int) -> torch.Tensor:
        if human_latent.ndim != 3 or human_latent.shape[-1] != HUMAN_LATENT_DIM:
            raise ValueError("expected Human latent [B,T,128]")
        return self._decode(self.human_decoder, human_latent, target_len)

    def encode_joint(
        self,
        human: torch.Tensor,
        camera: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_human(human)
        self._check_camera(human, camera)
        human_latent = self.encode_human(human)
        camera_latent = self.camera_encoder(camera.transpose(1, 2)).transpose(1, 2)
        return human_latent, camera_latent

    def decode_joint(
        self,
        human_latent: torch.Tensor,
        camera_latent: torch.Tensor,
        target_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if camera_latent.ndim != 3 or camera_latent.shape[-1] != CAMERA_LATENT_DIM:
            raise ValueError("expected camera latent [B,T,64]")
        joint = torch.cat((human_latent, camera_latent), dim=-1)
        human = self.decode_human(human_latent, target_len)
        camera = self._decode(self.camera_decoder, joint, target_len)
        return human, camera
