"""Download AESOP demo inputs, evaluation assets, or training features."""

import argparse
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "RipeMangoBox/AESOP"
TRAIN_DATA = "RipeMangoBox/AESOP-Train"
TEST_DATA = "RipeMangoBox/AESOP-PureTest"
UPSTREAM = "robin-courant/pulpmotion-data"
DEMO = ("smpl_rifke", "caption_cam_clip", "caption_char_clip")
TRAIN = (*DEMO, "traj", "intrinsics")
TEST = (*TRAIN, "proj_joints", "cam_segments", "caption_char_distillbert")
ROOT = Path(__file__).resolve().parents[1]


def feature_file(role, clip):
    if role.startswith("caption_"):
        return f"{role}/seq/{clip}.npy"
    return f"{role}/{clip}.{'txt' if role == 'traj' else 'npy'}"


def unpack(archive, destination, roles, ids):
    """Extract only the expected regular files. Preserve existing user data."""
    expected = {feature_file(role, clip) for role in roles for clip in ids}
    destination = destination.resolve()
    with tarfile.open(archive, "r|gz", bufsize=256 * 1024) as stream:
        for entry in stream:
            name = entry.name.removeprefix("./")
            if name not in expected:
                continue
            path = destination / name
            if not entry.isfile() or not path.resolve().is_relative_to(destination):
                raise ValueError(f"Invalid feature path {name}")
            expected.remove(name)
            data = stream.extractfile(entry).read()
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"Different file exists at {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
    if expected:
        raise ValueError(f"{archive} is missing {len(expected)} files, including {min(expected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("demo", "eval", "train"))
    parser.add_argument(
        "--upstream",
        action="store_true",
        help="Extract the training split from the original Pulp Motion archives.",
    )
    args = parser.parse_args()
    if args.upstream and args.task != "train":
        parser.error("--upstream only applies to train")
    train = args.task == "train"
    demo = args.task == "demo"
    split = "train" if train else "pure_test"
    ids = (ROOT / "splits" / f"{split}_ids.txt").read_text().splitlines()
    if demo:
        ids = ids[:1]
    if not train:
        weights = ["aesop.pt"] if demo else ["aesop.pt", "aesop_2.pt", "aesop_3.pt"]
        for filename in weights:
            hf_hub_download(MODEL, filename, local_dir=ROOT / "checkpoints")
    repo = TRAIN_DATA if train else TEST_DATA
    if args.upstream:
        repo = UPSTREAM
    roles = TRAIN if train else TEST
    archives = {"demo": DEMO} if demo else {role: (role,) for role in roles}
    for name, groups in archives.items():
        filename = ("tars/" if args.upstream else "") + name + ".tar.gz"
        archive = hf_hub_download(repo, filename, repo_type="dataset")
        print(f"Extracting {name} for {len(ids):,} clips")
        unpack(archive, ROOT / "data", groups, ids)
    if args.task == "eval":
        snapshot_download(
            "robin-courant/pulpmotion-models",
            allow_patterns=["clatr/*", "tmr/*", "smpl/J_regressor_extra.npy"],
            local_dir=ROOT / "checkpoints" / "metrics",
        )
    print(f"Prepared {args.task} inputs in {ROOT / 'data'}")


if __name__ == "__main__":
    main()
