"""Training-set whitening and inverse transforms."""

from __future__ import annotations

import math
from typing import Any

import torch

HUMAN_DIM, CAMERA_DIM, LATENT_FRAMES = 128, 64, 75


def latent_valid_mask(lengths: torch.Tensor) -> torch.Tensor:
    latent_lengths = torch.ceil(lengths.float() / 4.0).long().clamp(1, LATENT_FRAMES)
    return torch.arange(LATENT_FRAMES)[None] < latent_lengths[:, None]


def validate_stats(stats: dict[str, Any], *, camera_dim: int = CAMERA_DIM) -> dict[str, Any]:
    total_dim = HUMAN_DIM + camera_dim
    required = {
        "mean",
        "std",
        "count",
        "eps",
        "full_covariance",
        "full_covariance_ridge",
    }
    missing = sorted(required.difference(stats))
    if missing:
        raise ValueError(f"latent stats missing fields: {missing}")
    mean = torch.as_tensor(stats["mean"]).float()
    std = torch.as_tensor(stats["std"]).float()
    if mean.shape != (total_dim,) or std.shape != (total_dim,):
        raise ValueError("latent mean/std shape mismatch")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("latent mean/std is non-finite")
    if bool((std <= 0).any()):
        raise ValueError("latent std must be positive")
    covariance = stats["full_covariance"]
    if set(covariance) != {"human", "camera"}:
        raise ValueError("full covariance must contain Human and Camera records")
    ridge = float(stats["full_covariance_ridge"])
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError("full covariance ridge must be positive")
    for key, dim in (("human", HUMAN_DIM), ("camera", camera_dim)):
        record = covariance[key]
        cov_mean = torch.as_tensor(record["mean"]).float()
        chol = torch.as_tensor(record["chol"]).float()
        if cov_mean.shape != (dim,) or chol.shape != (dim, dim):
            raise ValueError(f"{key} covariance shape mismatch")
        if not torch.isfinite(cov_mean).all() or not torch.isfinite(chol).all():
            raise ValueError(f"{key} covariance is non-finite")
        if not torch.equal(chol, torch.tril(chol)) or bool((torch.diagonal(chol) <= 0).any()):
            raise ValueError(f"{key} Cholesky factor is invalid")
        if int(record["count"]) <= 0 or float(record["ridge"]) != ridge:
            raise ValueError(f"{key} covariance provenance mismatch")
    return {**stats, "mean": mean, "std": std}


def normalize_latent(
    latent: torch.Tensor,
    valid: torch.Tensor,
    stats: dict[str, Any],
    *,
    camera_dim: int = CAMERA_DIM,
) -> torch.Tensor:
    total_dim = HUMAN_DIM + camera_dim
    stats = validate_stats(stats, camera_dim=camera_dim)
    mean = stats["mean"].to(device=latent.device, dtype=latent.dtype)[None, :, None]
    std = stats["std"].to(device=latent.device, dtype=latent.dtype)[None, :, None]
    result = (latent - mean) / std
    for start, end, key in (
        (0, HUMAN_DIM, "human"),
        (HUMAN_DIM, total_dim, "camera"),
    ):
        record = stats["full_covariance"][key]
        cov_mean = torch.as_tensor(record["mean"], device=latent.device, dtype=latent.dtype)
        chol = torch.as_tensor(record["chol"], device=latent.device, dtype=latent.dtype)
        flat = result[:, start:end].transpose(1, 2).reshape(-1, end - start)
        whitened = torch.linalg.solve_triangular(
            chol,
            (flat - cov_mean).transpose(0, 1),
            upper=False,
        ).transpose(0, 1)
        result[:, start:end] = whitened.reshape(
            latent.shape[0], latent.shape[-1], end - start
        ).transpose(1, 2)
    return result.masked_fill(~valid[:, None].to(result.device), 0.0)


def denormalize_latent(
    latent: torch.Tensor,
    valid: torch.Tensor,
    stats: dict[str, Any],
    *,
    camera_dim: int = CAMERA_DIM,
) -> torch.Tensor:
    total_dim = HUMAN_DIM + camera_dim
    stats = validate_stats(stats, camera_dim=camera_dim)
    result = latent.clone()
    for start, end, key in (
        (0, HUMAN_DIM, "human"),
        (HUMAN_DIM, total_dim, "camera"),
    ):
        record = stats["full_covariance"][key]
        cov_mean = torch.as_tensor(record["mean"], device=latent.device, dtype=latent.dtype)
        chol = torch.as_tensor(record["chol"], device=latent.device, dtype=latent.dtype)
        flat = result[:, start:end].transpose(1, 2).reshape(-1, end - start)
        restored = flat @ chol.transpose(0, 1) + cov_mean
        result[:, start:end] = restored.reshape(
            latent.shape[0], latent.shape[-1], end - start
        ).transpose(1, 2)
    mean = stats["mean"].to(device=latent.device, dtype=latent.dtype)[None, :, None]
    std = stats["std"].to(device=latent.device, dtype=latent.dtype)[None, :, None]
    result = result * std + mean
    return result.masked_fill(~valid[:, None].to(result.device), 0.0)
