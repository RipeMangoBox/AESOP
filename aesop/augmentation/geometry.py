"""World-space geometry shared by both camera augmentations (30 fps, metres)."""

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from ..features import VELOCITY_MEAN, VELOCITY_STD, camera_features, root_xyz


def integrated_centers(camera, root, mean, std):
    # Ignore the first decoded velocity and anchor to the first relative position.
    anchor = root[0] + (camera[0, 2:5] * std + mean)
    velocity = torch.zeros_like(root)
    velocity[1:] = camera[1:, 11:] * camera.new_tensor(
        VELOCITY_STD
    ) + camera.new_tensor(VELOCITY_MEAN)
    return anchor + velocity.cumsum(0)


@dataclass
class Shot:
    human: torch.Tensor  # normalized [T,199]
    camera: torch.Tensor  # [T,14]
    root: torch.Tensor
    joints: torch.Tensor
    center: torch.Tensor
    rotation: torch.Tensor
    distance_mean: torch.Tensor
    distance_std: torch.Tensor

    @classmethod
    def from_features(cls, human, camera, ae):
        raw = human * ae.human_std + ae.human_mean
        root = root_xyz(raw)
        yaw = raw[:, 3].cumsum(0)[:, None]
        x, y, z = raw[:, 136:].reshape(-1, 21, 3).unbind(-1)
        offsets = torch.stack(
            (yaw.cos() * x - yaw.sin() * y, yaw.sin() * x + yaw.cos() * y, z), -1
        )
        joints = torch.cat((root[:, None], root[:, None] + offsets), 1)
        right = F.normalize(camera[:, 5:8], dim=-1)
        down = camera[:, 8:11]
        down = F.normalize(down - (right * down).sum(-1, keepdim=True) * right, dim=-1)
        rot = torch.stack((right, down, torch.linalg.cross(right, down)), -1)
        return cls(
            human,
            camera,
            root,
            joints,
            integrated_centers(camera, root, ae.distance_mean, ae.distance_std),
            rot,
            ae.distance_mean,
            ae.distance_std,
        )

    def translated(self, center):
        """Update only relative position and world velocity, keeping t=0 anchored."""
        c = self.camera.clone()
        c[:, 2:5] = (center - self.root - self.distance_mean) / self.distance_std
        c[0, 11:] = 0
        c[1:, 11:] = (center.diff(dim=0) - c.new_tensor(VELOCITY_MEAN)) / c.new_tensor(
            VELOCITY_STD
        )
        if not c.isfinite().all():
            raise ValueError("Non-finite camera features")
        integrated = integrated_centers(
            c, self.root, self.distance_mean, self.distance_std
        )
        if (integrated - center).abs().max() > 2e-4:
            raise ValueError("Target position and velocity disagree")
        return replace(self, center=integrated, camera=c)

    def project(self):
        xyz = (self.joints - self.center[:, None]) @ self.rotation
        depth = xyz[..., 2]
        half_fov = self.camera[:, [1, 0]].clamp(1e-3, 3.13) * 0.5
        uv = 0.5 + 0.5 * xyz[..., :2] / (
            depth.clamp_min(1e-4)[..., None] * half_fov.tan()[:, None]
        )
        usable = (depth > 1e-4) & uv.isfinite().all(-1)
        visible = usable & ((uv >= 0) & (uv <= 1)).all(-1)
        return uv, usable, visible


def load_shot(data, sid, ae):
    """Read unnormalized Pulp Motion arrays from the public training download."""

    def array(role):
        return torch.from_numpy(
            np.load(data / role / f"{sid}.npy", allow_pickle=False)
        ).float()

    k = array("intrinsics")
    n = len(k)
    h = array("smpl_rifke")[:n]
    pose = torch.from_numpy(
        np.loadtxt(data / "traj" / f"{sid}.txt", dtype=np.float32)
    ).reshape(-1, 3, 4)
    if not 1 <= n <= 300 or h.shape != (n, 199) or k.shape != (n, 4) or len(pose) != n:
        raise ValueError(
            f"Invalid paired shapes for {sid}: {h.shape} {pose.shape} {k.shape}"
        )
    if not all(t.isfinite().all() for t in (h, pose, k)) or (k <= 0).any():
        raise ValueError(f"Invalid Pulp Motion features for {sid}")
    camera = camera_features(pose, k, h, ae)
    shot = Shot.from_features((h - ae.human_mean) / ae.human_std, camera, ae)
    if (shot.center - pose[:, :, 3]).abs().max() > 2e-4:
        raise ValueError(f"Inconsistent camera velocities for {sid}")
    return shot
