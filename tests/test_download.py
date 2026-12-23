import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from scripts import download
from scripts.download import DEMO, feature_file, unpack


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data"
        self.archive = self.root / "sample.tar.gz"
        with tarfile.open(self.archive, "w:gz") as writer:
            names = ["./" + feature_file(role, "sample") for role in DEMO]
            for name in names + ["../outside.txt", "smpl_rifke/unused.npy"]:
                member = tarfile.TarInfo(name)
                member.size = 3
                writer.addfile(member, io.BytesIO(b"abc"))

    def test_expected_files_only(self):
        for _ in range(2):
            unpack(self.archive, self.data, DEMO, ["sample"])
        self.assertEqual(len(list(self.data.rglob("*.npy"))), 3)
        self.assertFalse((self.root / "outside.txt").exists())
        self.assertEqual(
            (self.data / "caption_char_clip/seq/sample.npy").read_bytes(), b"abc"
        )

    def test_training_sources(self):
        (self.root / "splits").mkdir()
        (self.root / "splits/train_ids.txt").write_text("sample\n")
        for flags, repo, prefix in [
            ([], "RipeMangoBox/AESOP-Train", ""),
            (["--upstream"], "robin-courant/pulpmotion-data", "tars/"),
        ]:
            with (
                self.subTest(repo=repo),
                patch("sys.argv", ["download.py", "train", *flags]),
                patch.object(download, "ROOT", self.root),
                patch.object(
                    download, "hf_hub_download", return_value=self.archive
                ) as fetch,
                patch.object(download, "unpack") as extract,
                patch("builtins.print"),
            ):
                download.main()
                self.assertEqual(
                    fetch.call_args_list,
                    [
                        call(repo, f"{prefix}{role}.tar.gz", repo_type="dataset")
                        for role in download.TRAIN
                    ],
                )
                self.assertEqual(
                    extract.call_args_list,
                    [
                        call(self.archive, self.data, (role,), ["sample"])
                        for role in download.TRAIN
                    ],
                )

    def test_incomplete_archive(self):
        with self.assertRaises(ValueError):
            unpack(self.archive, self.data, DEMO, ["missing"])

    def test_conflicting_input(self):
        unpack(self.archive, self.data, DEMO, ["sample"])
        existing = self.data / "smpl_rifke/sample.npy"
        existing.write_bytes(b"xyz")
        with self.assertRaises(FileExistsError):
            unpack(self.archive, self.data, DEMO, ["sample"])
        self.assertEqual(existing.read_bytes(), b"xyz")


if __name__ == "__main__":
    unittest.main()
