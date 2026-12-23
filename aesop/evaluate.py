"""Evaluate AESOP on the pure-test split using the PulpMotion evaluator."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .features import camera_features, decode_camera, read_tokens
from .metrics import summarize
from .pipeline import AESOP, text_batch


def load_clip(root, sid, model, trusted):
    def array(folder):
        return torch.from_numpy(
            np.load(root / folder / (sid + ".npy"), allow_pickle=False)
        ).float()

    def text(name, dim=512):
        return read_tokens(root / name / "seq" / (sid + ".npy"), dim, trusted=trusted)

    k = array("intrinsics")
    n = len(k)
    # A motion can extend past the final camera frame in the source dataset.
    h = array("smpl_rifke")[:n]
    if h.shape != (n, 199) or not 1 <= n <= 300:
        raise ValueError(f"Invalid paired motion length for {sid}")
    h_norm = (h - model.ae.human_mean.cpu()) / model.ae.human_std.cpu()
    pose = torch.eye(4).repeat(n, 1, 1)
    pose[:, :3] = torch.from_numpy(
        np.loadtxt(root / "traj" / (sid + ".txt"), dtype=np.float32)
    ).view(n, 3, 4)
    segments = array("cam_segments").long()
    labels = segments[np.linspace(0, len(segments) - 1, num=n, dtype=int)]
    xy = array("proj_joints")[:, [0, 6, 7, 8, 15, 16, 17, 20, 21], :2]
    center = k[:, None, 2:]
    projected = ((xy - center) / center * xy.new_tensor([1, -1])).clamp(-2, 2).reshape(n, 18)
    return {
        "h": h_norm,
        "c": camera_features(pose, k, h, model.ae),
        "pose": pose,
        "k": k,
        "proj": projected,
        "labels": labels,
        "ht": text("caption_char_clip"),
        "ct": text("caption_cam_clip"),
        "tmr": text("caption_char_distillbert", 768),
    }


class Evaluator:
    def __init__(self, pulp, assets, model):
        sys.path[:0] = [str(pulp.resolve()), str(pulp.resolve() / "src")]
        # PulpMotion uses an externally supplied SMPL model and frozen encoders.
        from src.callbacks.camera_metrics import CameraMetricCallback
        from src.callbacks.human_metrics import HumanMetricCallback
        from src.metrics.encoders.clatr import ACTORStyleEncoder as CameraEncoder
        from src.metrics.encoders.clatr import CLaTr
        from src.metrics.encoders.tmr import TMR
        from src.metrics.encoders.tmr import ACTORStyleEncoder as HumanEncoder
        from src.metrics.segment import SegmentMetrics
        from utils.rifke_utils import smpldata_to_bodymodel, smplrifkefeats_to_smpldata
        from utils.smpl_utils import SMPL

        self.unpack = smplrifkefeats_to_smpldata
        self.body = smpldata_to_bodymodel
        self.segment = SegmentMetrics
        self.model = model
        self.smpl = SMPL(str(assets / "smpl")).cuda().eval()
        self.he = (
            TMR(
                HumanEncoder(263, True, num_layers=6),
                HumanEncoder(768, True, num_layers=6),
                vae=True,
                sample_mean=True,
                checkpoint_dir=str(assets / "tmr"),
                stats_dir=str(assets / "tmr"),
            )
            .cuda()
            .eval()
        )
        self.ce = (
            CLaTr(
                traj_encoder=CameraEncoder(9, True, num_layers=6),
                text_encoder=CameraEncoder(512, True, num_layers=6),
                vae=True,
                sample_mean=True,
                checkpoint_dir=str(assets / "clatr"),
                stats_dir=str(assets / "clatr"),
            )
            .cuda()
            .eval()
        )
        self.hc = HumanMetricCallback(self.he)
        self.cc = CameraMetricCallback(1, self.ce, do_segments=False)

    def joints(self, normalized):
        raw = normalized * self.model.ae.human_std + self.model.ae.human_mean
        joints, poses = self.unpack(raw, batch=True)
        return self.body(self.smpl, joints, poses, batch_size=8).joints[:, :, :22]

    def human_embedding(self, joints, mask):
        x, _ = self.hc.get_guofeat(joints, mask)
        return self.he.encode({"x": x, "mask": mask[:, :-1] & mask[:, 1:]})

    def camera_embedding(self, poses, mask):
        return self.ce.encode({"x": self.cc.get_clatrfeat(poses), "mask": mask})

    @staticmethod
    def project(joints, poses, k, mask):
        points = joints[mask][:, [0, 6, 7, 8, 15, 16, 17, 20, 21]]
        pose = poses[mask]
        xyz = (points - pose[:, None, :3, 3]) @ pose[:, :3, :3]
        intr = k[mask]
        xy = xyz[:, :, :2] / xyz[:, :, 2:].clamp_min(torch.finfo(xyz.dtype).eps)
        xy = xy * (intr[:, None, :2] / intr[:, None, 2:]) * xy.new_tensor([1, -1])
        xy[xyz[:, :, 2] <= 0] = 2
        return xy.clamp(-2, 2).reshape(-1, 18)

    def batch(self, ids, clips, seed=None):
        def group(key):
            return [row[key] for row in clips]

        def padded(values):
            result = values[0].new_zeros(len(values), 300, *values[0].shape[1:])
            for j, x in enumerate(values):
                result[j, : len(x)] = x
            return result.cuda()

        ns = list(map(len, group("h")))
        mask = torch.arange(300, device="cuda")[None] < torch.tensor(ns, device="cuda")[:, None]
        reference = padded(group("pose"))
        human_gt = self.joints(padded(group("h")))
        tokens, tm = text_batch(group("ct"), "cuda")
        ct = self.ce.encode(
            {
                "x": F.pad(tokens, (0, 0, 0, 77 - tokens.size(1))),
                "mask": F.pad(tm, (0, 77 - tm.size(1))),
            }
        )
        tokens, tm = text_batch(group("tmr"), "cuda", dim=768)
        ht = self.he.encode({"x": tokens, "mask": tm})
        result = {
            "ids": ids,
            "lengths": ns,
            "cref": self.camera_embedding(reference, mask).cpu(),
            "href": self.human_embedding(human_gt, mask).cpu(),
            "ctext": ct.cpu(),
            "htext": ht.cpu(),
            "proj": torch.cat(group("proj")),
        }
        modes = {
            "ae": [self.model.reconstruct(row["h"], row["c"]) for row in clips],
            "given": self.model.generate(ns, group("ct"), motions=group("h"), seed=seed),
            "joint": self.model.generate(ns, group("ct"), human_text=group("ht"), seed=seed),
        }
        for task, outputs in modes.items():
            hs, _ = zip(*outputs)
            camera = []
            intrinsics = padded(group("k"))
            seg = self.segment(27)
            for i, (h, c) in enumerate(outputs):
                raw = h * self.model.ae.human_std + self.model.ae.human_mean
                pose, fov = decode_camera(c, raw, self.model.ae)
                n = len(c)
                k = intrinsics[i, :n]
                focal = (
                    k[:, 3] / torch.tan(fov[:, 0] / 2) + k[:, 2] / torch.tan(fov[:, 1] / 2)
                ) / 2 + 1e-6
                k[:, :2] = torch.nan_to_num(focal, nan=0.0, posinf=1e6, neginf=-1e6)[:, None]
                seg.update(
                    pose.cpu()[None], clips[i]["labels"][None], torch.ones(1, n, dtype=torch.bool)
                )
                camera.append(pose)
            cam = padded(camera)
            joints = self.joints(padded(hs))
            relative = cam[:, :, :3, :3].transpose(-1, -2) @ reference[:, :, :3, :3]
            angles = torch.acos(
                ((relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1) / 2).clamp(-1, 1)
            ).rad2deg()

            def mean(x, mask=mask):
                return ((x * mask).sum(1) / mask.sum(1)).cpu()

            row = {
                "camera": self.camera_embedding(cam, mask).cpu(),
                "projection": self.project(joints, cam, intrinsics, mask).cpu(),
                "Rot": mean(angles),
                "pred": torch.cat(seg.pred_segments).cpu(),
                "target": torch.cat(seg.target_segments).cpu(),
            }
            if task != "joint":
                row["ADE"] = mean((cam[:, :, :3, 3] - reference[:, :, :3, 3]).norm(dim=-1))
            if task != "given":
                row["human"] = self.human_embedding(joints, mask).cpu()
            result[task] = row
        return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=Path("checkpoints/aesop.pt"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--assets", type=Path, default=Path("checkpoints/metrics"))
    p.add_argument("--pulp", type=Path, default=Path("external/pulp-motion"))
    p.add_argument("--ids", type=Path, default=Path("splits/pure_test_ids.txt"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trusted-tokens", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="Use the first 32 examples only")
    args = p.parse_args()
    ids = args.ids.read_text().splitlines()
    if args.smoke:
        ids = ids[:32]
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = AESOP(args.weights, "cuda")
    evaluator = Evaluator(args.pulp, args.assets, model)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    for start in range(0, len(ids), 32):
        current = ids[start : start + 32]
        clips = [load_clip(args.data, sid, model, args.trusted_tokens) for sid in current]
        batch_seed = None if args.seed is None else args.seed + start
        scores = evaluator.batch(current, clips, seed=batch_seed)
        torch.save(scores, root / f"{start}.pt")
        print(f"{start + len(current)} / {len(ids)}", flush=True)
    result = summarize(root)
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
