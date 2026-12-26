"""Load exported pairs with a shared human input and paired camera conditions."""

import json
from pathlib import Path

import numpy as np
import torch

from ..features import read_tokens
from .ipa import null_intensity


class PairDataset:
    """One element per factual/augmented comparison in the exported split.

    The caller provides the template index or null exposure occurrence to vary
    captions and labels reproducibly. Camera latents are unnormalized.
    """

    def __init__(self, pair_root, data_root, split="train", *, trusted_tokens=False):
        if split not in ("train", "dev"):
            raise ValueError("split must be train or dev")
        self.root = Path(pair_root)
        self.data = Path(data_root)
        self.split = self.root / split
        self.trusted_tokens = trusted_tokens
        self.rows = []
        with (self.split / "index.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                self.rows.extend((row, pair) for pair in row["pairs"])

    def __len__(self):
        return len(self.rows)

    def get(self, index, *, template=0, occurrence=0):
        row, pair = self.rows[index]
        sid, frames = row["sample_id"], row["frames"]
        with np.load(self.split / f"{sid}.npz", allow_pickle=False) as arrays:
            camera = torch.from_numpy(
                np.stack([arrays["factual"], arrays[pair["target"]]])
            )
            latent = torch.from_numpy(
                np.stack([arrays["factual_z"], arrays[pair["target"] + "_z"]])
            )
        human = torch.from_numpy(
            np.load(self.data / "smpl_rifke" / f"{sid}.npy", allow_pickle=False)[
                :frames
            ]
        ).float()
        if (
            human.shape != (frames, 199)
            or camera.shape != (2, frames, 14)
            or latent.shape != (2, (frames + 3) // 4, 64)
        ):
            raise ValueError(f"Invalid pair arrays for {sid}")
        if "prompts" in row:
            texts = row["prompts"][template]
            with np.load(self.root / "prompts.npz", allow_pickle=False) as bank:
                text = tuple(torch.from_numpy(bank[value]).float() for value in texts)
        else:
            tokens = read_tokens(
                self.data / row["camera_text"], trusted=self.trusted_tokens
            )
            text = (tokens, tokens)
        intensity = (
            null_intensity(sid, occurrence)
            if row["kind"] == "null"
            else pair["intensity"]
        )
        return {
            "sample_id": sid,
            "human199": human,
            "camera14": camera,
            "camera64": latent,
            "camera_text": text,
            "intensity": torch.tensor([1.0, intensity]),
            "frames": frames,
        }

    def __getitem__(self, index):
        return self.get(index)
