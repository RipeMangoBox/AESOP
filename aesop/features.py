"""Conversions between the 199D/14D streams and PulpMotion coordinates."""

import numpy as np
import torch
from torch.nn.functional import normalize

# Camera velocity normalization from the PulpMotion traj_raw configuration.
VELOCITY_MEAN = (-0.0006390940397977829, 0.0016932383878156543, -1.6206631698878482e-05)
VELOCITY_STD = (0.06400750577449799, 0.11818476021289825, 0.03880063816905022)


def read_tokens(path, dim=512, *, trusted=False):
    """Pick the first caption. Object-array archives require explicitly trusted input."""
    arr = np.load(path, allow_pickle=trusted)
    if arr.ndim in (1, 3):
        arr = arr[0]
    t = torch.tensor(np.asarray(arr, dtype=np.float32))
    if t.ndim != 2 or t.shape[1] != dim or not len(t) or not t.isfinite().all():
        raise ValueError(f"Invalid caption sequence at {path}")
    return t


def root_xyz(human):
    angle = human[:, 3].cumsum(0)
    co, si = angle.cos(), angle.sin()
    x, y = human[:, 1], human[:, 2]
    velocity = torch.stack((co * x - si * y, si * x + co * y), dim=1)
    xy = torch.cat((torch.zeros_like(velocity[:1]), velocity[:-1].cumsum(0)))
    return torch.cat((xy, human[:, :1]), 1)


def camera_features(c2w, intrinsics, human, ae):
    t = c2w[:, :3, 3]
    fov = 2 * torch.atan(intrinsics[:, [3, 2]] / intrinsics[:, [1, 0]])
    d = (t - root_xyz(human) - ae.distance_mean.to(t)) / ae.distance_std.to(t)
    r = c2w[:, :3, :2].transpose(1, 2).reshape(-1, 6)
    v = (t.diff(dim=0) - t.new_tensor(VELOCITY_MEAN)) / t.new_tensor(VELOCITY_STD)
    v = torch.cat((torch.zeros_like(t[:1]), v))
    return torch.cat((torch.nan_to_num(fov), d, r, v), 1)


def decode_camera(c, human_raw, ae):
    """Decode camera-to-world poses. FOV is returned in vertical, horizontal order."""
    x = normalize(c[:, 5:8], dim=-1, eps=1e-8)
    z = normalize(torch.linalg.cross(x, c[:, 8:11]), dim=-1, eps=1e-8)
    y = torch.linalg.cross(z, x)
    v = c[:, 11:14].clone()
    v[1:] = v[1:] * c.new_tensor(VELOCITY_STD) + c.new_tensor(VELOCITY_MEAN)
    anchor = c[0, 2:5] * ae.distance_std.to(c) + ae.distance_mean.to(c) + root_xyz(human_raw)[0]
    pose = torch.eye(4, device=c.device, dtype=c.dtype).repeat(len(c), 1, 1)
    pose[:, :3, :3] = torch.stack((x, y, z), dim=2)
    pose[:, :3, 3] = v.cumsum(0) + anchor
    return pose, c[:, :2]
