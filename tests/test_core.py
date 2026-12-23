import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from aesop.evaluate import load_clip
from aesop.features import camera_features, decode_camera
from aesop.metrics import caption_f1, frechet, prdc, similarity
from aesop.pipeline import AESOP, text_batch


class Tests(unittest.TestCase):
    def test_geometry(self):
        poses = torch.eye(4).repeat(37, 1, 1)
        poses[:, 0, 3] = torch.linspace(-1, 3, len(poses))
        h = torch.zeros(37, 199)
        k = torch.tensor([500.0, 500.0, 320.0, 240.0]).expand(37, 4)
        ae = SimpleNamespace(distance_std=torch.ones(3), distance_mean=torch.ones(3))
        c = camera_features(poses, k, h, ae)
        recovered, _ = decode_camera(c, h, ae)
        torch.testing.assert_close(poses, recovered)

    def test_paired_lengths(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ae = SimpleNamespace(
                human_mean=torch.zeros(199),
                human_std=torch.ones(199),
                distance_mean=torch.zeros(3),
                distance_std=torch.ones(3),
            )
            model = SimpleNamespace(ae=ae)
            (root / "traj").mkdir()
            np.savetxt(root / "traj/clip.txt", np.tile(np.eye(4)[:3].reshape(1, 12), (5, 1)))
            arrays = {
                "smpl_rifke": np.zeros((6, 199)),
                "intrinsics": np.tile([500, 500, 320, 240], (5, 1)),
                "cam_segments": np.arange(6),
                "proj_joints": np.ones((5, 22, 3)),
                "caption_cam_clip/seq": np.ones((2, 512)),
                "caption_char_clip/seq": np.ones((3, 512)),
                "caption_char_distillbert/seq": np.ones((3, 768)),
            }
            for role, value in arrays.items():
                (root / role).mkdir(parents=True)
                np.save(root / role / "clip.npy", value)
            clip = load_clip(root, "clip", model, trusted=False)
            self.assertEqual(clip["h"].shape, (5, 199))
            self.assertEqual(clip["c"].shape, (5, 14))
            self.assertEqual(clip["labels"].tolist(), [0, 1, 2, 3, 5])
            np.save(root / "smpl_rifke/clip.npy", np.zeros((4, 199)))
            with self.assertRaises(ValueError):
                load_clip(root, "clip", model, trusted=False)

    def test_caption_dimensions(self):
        seq = [torch.ones(4, 768), torch.ones(2, 768)]
        padded, mask = text_batch(seq, "cpu", dim=768)
        self.assertEqual(padded.shape, (2, 4, 768))
        self.assertEqual(mask.sum(1).tolist(), [4, 2])
        with self.assertRaises(ValueError):
            text_batch(seq, "cpu")

    def test_metrics(self):
        x = torch.randn(100, 6, generator=torch.Generator().manual_seed(3))
        self.assertAlmostEqual(frechet(x, x), 0, places=6)
        self.assertAlmostEqual(similarity(x, x), 100, places=4)
        self.assertEqual(prdc(x, x)["Recall"], 1)
        self.assertEqual(caption_f1(torch.tensor([0, 1]), torch.tensor([0, 1])), 1)
        self.assertAlmostEqual(caption_f1(torch.tensor([0, 0]), torch.tensor([0, 1])), 1 / 3)

    @unittest.skipUnless(
        os.getenv("AESOP_WEIGHTS"), "Set AESOP_WEIGHTS to test an inference bundle"
    )
    def test_inference(self):
        m = AESOP(os.environ["AESOP_WEIGHTS"], "cpu")
        torch.set_num_threads(2)
        t = [torch.randn(5, 512)]
        h = [torch.zeros(9, 199)]
        a, b = m.reconstruct(h[0], torch.zeros(9, 14))
        self.assertEqual(a.shape, (9, 199))
        self.assertEqual(b.shape, (9, 14))
        g = m.generate([9], t, motions=h)[0]
        self.assertEqual(g[1].shape, (9, 14))
        j = m.generate([9], t, human_text=t, seed=0)[0]
        j2 = m.generate([9], t, human_text=t, intensity=1.5, seed=0)[0]
        torch.testing.assert_close(j[0], j2[0], rtol=0, atol=0)
        self.assertFalse(torch.equal(j[1], j2[1]))
        with self.assertRaises(ValueError):
            m.generate([301], t, human_text=t)


if __name__ == "__main__":
    unittest.main()
