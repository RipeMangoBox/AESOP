import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from aesop.augmentation import calibrate, dpa, ipa, mine
from aesop.augmentation.build import build, read_manifest, targets
from aesop.augmentation.geometry import Shot
from aesop.augmentation.pairs import PairDataset
from aesop.augmentation.screen import load_ae, reconstruct
from aesop.features import camera_features
from aesop.models.autoencoder import Autoencoder

SPLITS = Path(__file__).resolve().parents[1] / "splits"


def example(kind, frames=101):
    # Z-up, the camera points along +Y at a stationary subject.
    motion = torch.zeros(frames, 199)
    motion[:, 0] = 1.0
    motion[:, 138::3] = torch.linspace(-0.7, 0.7, 21)
    pose = torch.eye(4).repeat(frames, 1, 1)
    pose[:, :3, :3] = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    pose[:, :3, 3] = torch.tensor([0.0, -4.0, 1.0])
    if kind == "truck":
        pose[:, 0, 3] = torch.linspace(0, 0.65, frames)
    if kind == "dolly":
        pose[:, 1, 3] += torch.linspace(0, 1.0, frames)
    k = torch.tensor([500.0, 500.0, 320.0, 240.0]).expand(frames, 4)
    return motion, pose, k


class AugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.stats = (torch.zeros(199), torch.ones(199), torch.zeros(3), torch.ones(3))
        cls.ae = Autoencoder(*cls.stats).eval()

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def shot(self, kind):
        h, pose, k = example(kind)
        return Shot.from_features(h, camera_features(pose, k, h, self.ae), self.ae)

    def test_paper_sources(self):
        train = (SPLITS / "train_ids.txt").read_text().splitlines()
        test = set((SPLITS / "pure_test_ids.txt").read_text().splitlines())
        rows = read_manifest(SPLITS / "augmentation.tsv", train)
        self.assertEqual(len(rows), 12101)
        self.assertFalse(test.intersection(sid for sid, _, _ in rows))
        groups = Counter((split, kind) for _, split, kind in rows)
        self.assertEqual(
            groups,
            {
                ("train", "truck_left"): 167,
                ("train", "truck_right"): 59,
                ("train", "dolly_in"): 349,
                ("train", "dolly_out"): 26,
                ("train", "active"): 8000,
                ("dev", "active"): 1000,
                ("train", "null"): 2000,
                ("dev", "null"): 500,
            },
        )
        videos = {
            s: {
                sid.rsplit("_", 3)[0]
                for sid, split, k in rows
                if split == s and k in ("active", "null")
            }
            for s in ("train", "dev")
        }
        self.assertTrue(videos["train"].isdisjoint(videos["dev"]))

    def test_manifest_guards(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "pairs.tsv"
            row = "clip\ttrain\ttruck_left\n"
            for body in (
                row * 2,
                row.replace("clip", "excluded"),
                row.replace("train", "dev"),
            ):
                p.write_text("sample_id\tsplit\tkind\n" + body)
                with self.assertRaises(ValueError):
                    read_manifest(p, ["clip"])

    def test_captions(self):
        text = "The camera trucks right for the entire shot"
        self.assertEqual(dpa.parse_caption(text), "truck_right")
        self.assertIsNone(dpa.parse_caption(text + " and pans left"))
        self.assertIsNone(dpa.parse_caption("The camera trucks right."))
        for label in dpa.SIGN:
            for a, b in dpa.prompts(label):
                self.assertEqual(
                    sum(x != y for x, y in zip(a.split(), b.split(), strict=True)), 1
                )

    def test_direction_and_round_trip(self):
        for kind, label in (("truck", "truck_right"), ("dolly", "dolly_in")):
            s = self.shot(kind)
            other, event = dpa.construct(s, label, lambda pair: pair)
            axis = torch.tensor([1.0, 0.0, 0.0]) if kind == "truck" else None
            self.assertAlmostEqual(
                dpa.response(s, axis, event),
                -dpa.response(other, axis, event),
                places=5,
            )
            self.assertIsNone(dpa.construct(s, dpa.OPPOSITE[label]))
            self.assertIsNone(dpa.construct(s, label, lambda pair: (pair[0], pair[0])))
            self.assertEqual((event.start, event.end), (0, 100))
            self.assertTrue(torch.equal(s.camera[:, 5:11], other.camera[:, 5:11]))
            self.assertTrue(torch.equal(s.camera[:, :2], other.camera[:, :2]))
            self.assertIs(s.human, other.human)

    def test_direction_interval_and_tail(self):
        self.assertIsNone(dpa.find_event(torch.arange(44.0), 1))
        s = self.shot("truck")
        other = dpa.reflect(
            s, torch.tensor([1.0, 0.0, 0.0]), dpa.Event(12, 72, 0.39, False)
        )
        torch.testing.assert_close(s.center[:13], other.center[:13])
        torch.testing.assert_close(
            s.center[72:].diff(dim=0), other.center[72:].diff(dim=0)
        )

    def test_intensity(self):
        shot = self.shot("dolly")
        self.assertEqual(ipa.source_kind(shot), "active")
        variants = ipa.construct(shot, "sample", lambda seq: seq)
        self.assertAlmostEqual(variants["low"][1], 0.5132399274399417)
        self.assertAlmostEqual(variants["high"][1], 1.2143811929567496)
        for member, a, _ in variants.values():
            torch.testing.assert_close(member.center[0], shot.center[0])
            self.assertTrue(torch.equal(shot.camera[:, 5:11], member.camera[:, 5:11]))
            self.assertTrue(torch.equal(shot.camera[:, :2], member.camera[:, :2]))
            self.assertLessEqual(
                abs(
                    ipa.path_span(member.center)[0] / ipa.path_span(shot.center)[0] - a
                ),
                0.08,
            )
        self.assertIsNone(ipa.construct(shot, "sample", lambda seq: [shot] * 3))
        torch.testing.assert_close(ipa.scaled_center(shot.center, 1.0), shot.center)

    def test_null(self):
        s = self.shot("static")
        self.assertEqual(ipa.source_kind(s), "null")
        cameras, record = targets(s, "test", "null")
        self.assertEqual(list(cameras), ["factual"])
        self.assertIs(cameras["factual"], s.camera)
        self.assertEqual(record["pairs"][0]["target"], "factual")
        self.assertLess(ipa.null_intensity("test", 0), 1)
        self.assertGreater(ipa.null_intensity("test", 1), 1)

    def test_screening_autoencoder(self):
        s = self.shot("truck")
        other, _ = dpa.construct(s, "truck_right")
        with TemporaryDirectory() as root:
            path = Path(root) / "ae.pt"
            for cls in (Autoencoder,):
                torch.save(cls(*self.stats).state_dict(), path)
                model = load_ae(path)
                self.assertIsInstance(model, cls)
                a, b = reconstruct((s, other), model)
                torch.testing.assert_close(a.human, b.human)
                self.assertEqual(a.camera.shape, s.camera.shape)

    def test_export(self):
        with TemporaryDirectory() as root:
            data = Path(root)
            h, p, k = example("dolly")
            for role in ("smpl_rifke", "traj", "intrinsics"):
                (data / role).mkdir()
            np.save(data / "smpl_rifke/sample.npy", h.numpy())
            np.save(data / "intrinsics/sample.npy", k.numpy())
            np.savetxt(data / "traj/sample.txt", p[:, :3].reshape(-1, 12).numpy())
            token_dir = data / "caption_cam_clip/seq"
            token_dir.mkdir(parents=True)
            np.save(token_dir / "sample.npy", np.ones((3, 512), dtype=np.float32))
            dest = data / "result"
            rows = [("sample", "train", "active")]
            build(rows, data, dest, self.ae)
            meta = json.loads((dest / "train/index.jsonl").read_text())
            self.assertEqual([p["target"] for p in meta["pairs"]], ["low", "high"])
            with np.load(dest / "train/sample.npz", allow_pickle=False) as arrays:
                for name in ("factual", "low", "high"):
                    self.assertEqual(arrays[name].shape, (101, 14))
                    self.assertEqual(arrays[name + "_z"].shape, (26, 64))
            pair_dataset = PairDataset(dest, data)
            self.assertEqual(len(pair_dataset), 2)
            pair = pair_dataset[0]
            self.assertEqual(pair["human199"].shape, (101, 199))
            self.assertEqual(pair["camera14"].shape, (2, 101, 14))
            self.assertEqual(pair["camera64"].shape, (2, 26, 64))
            self.assertTrue(torch.equal(*pair["camera_text"]))
            with self.assertRaises(FileExistsError):
                build(rows, data, dest, self.ae)
            with self.assertRaises(FileNotFoundError):
                build([("absent", "train", "active")], data, data / "bad", self.ae)
            self.assertFalse((data / "bad").exists())

    def test_calibration_and_threshold_overrides(self):
        self.assertEqual(
            calibrate.calibration_label("The camera trucks right for the entire shot"),
            "truck_right",
        )
        self.assertIsNone(
            calibrate.calibration_label(
                "The camera trucks right for the entire shot, then pans left"
            )
        )
        features = {
            "a": [0.5, 0.0],
            "b": [-0.5, 0.0],
            "c": [0.0, -0.4],
            "d": [0.0, 0.001],
        }
        labels = {"a": "truck_right", "b": "truck_right", "c": "dolly_in", "d": "dolly_out"}
        selected, _ = calibrate.calibration_candidates(features, labels)
        self.assertEqual(selected, ["a", "c"])

        self.assertAlmostEqual(calibrate.mse_threshold([0.0, 0.0]), 1e-6)
        self.assertGreater(calibrate.mse_threshold([0.01, 0.02, 0.03]), 0.05)

        active_shot = self.shot("dolly")
        active_stats = ipa.source_statistics(active_shot)
        fast_stats = {
            **active_stats,
            "distance_max_m": active_stats["distance_max_m"] * 2.0,
            "speed_p95_mpf": active_stats["speed_p95_mpf"] * 2.0,
            "acceleration_p95_mpf2": active_stats["acceleration_p95_mpf2"] * 2.0,
            "jerk_p95_mpf3": active_stats["jerk_p95_mpf3"] * 2.0,
        }
        records = [dict(active_stats) for _ in range(24)] + [fast_stats]
        thresholds = calibrate.pilot_thresholds(records)
        self.assertGreaterEqual(thresholds["active_path_m"], 0.25)
        self.assertIn("distance_max_m", thresholds)
        self.assertIsNotNone(ipa.construct(active_shot, "sample", thresholds=thresholds))
        tight = {**thresholds, "speed_p95_mpf": 1e-6}
        self.assertIsNone(ipa.construct(active_shot, "sample", thresholds=tight))

        truck_shot = self.shot("truck")
        self.assertIsNotNone(
            dpa.construct(truck_shot, "truck_right", lambda pair: pair, mse_gate=1e-6)
        )
        self.assertTrue(callable(mine.mine))

        with TemporaryDirectory() as root:
            cal_path = Path(root) / "calibration.json"
            payload = {"ipa": thresholds, "dpa_mse": {"threshold": 0.012, "q995": 0.006, "count": 10}}
            cal_path.write_text(json.dumps(payload))
            loaded = calibrate.load_calibration(cal_path)
            self.assertEqual(loaded["ipa"], thresholds)
            self.assertAlmostEqual(loaded["dpa_mse"]["threshold"], 0.012)

            bad_path = Path(root) / "bad.json"
            bad_path.write_text(json.dumps({"ipa": {"active_path_m": 0.4}}))
            with self.assertRaises(ValueError):
                calibrate.load_calibration(bad_path)

            cameras, _ = targets(active_shot, "sample", "active", thresholds=thresholds)
            self.assertEqual(set(cameras), {"factual", "low", "high"})
            with self.assertRaises(ValueError):
                targets(active_shot, "sample", "active", thresholds=tight)

            data = Path(root) / "data"
            h, p, k = example("dolly")
            for role in ("smpl_rifke", "traj", "intrinsics"):
                (data / role).mkdir(parents=True)
            np.save(data / "smpl_rifke/sample.npy", h.numpy())
            np.save(data / "intrinsics/sample.npy", k.numpy())
            np.savetxt(data / "traj/sample.txt", p[:, :3].reshape(-1, 12).numpy())
            build([("sample", "train", "active")], data, Path(root) / "ok", self.ae, thresholds=thresholds)
            with self.assertRaises(ValueError):
                build([("sample", "train", "active")], data, Path(root) / "fail", self.ae, thresholds=tight)
            self.assertFalse((Path(root) / "fail").exists())
