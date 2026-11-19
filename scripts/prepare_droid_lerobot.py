"""Prepare LeRobot v3 DROID metadata and load frames on demand.

Usage:
  python scripts/prepare_droid_lerobot.py --prepare
  python scripts/prepare_droid_lerobot.py --check

Dependencies: torch, numpy, pyarrow, huggingface_hub, ffmpeg/ffprobe on PATH.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from huggingface_hub import hf_hub_download

REPO = "jellyho/droid_pnp_carrot_lerobot"
PARQUET = "data/chunk-000/file-000.parquet"
EPISODES = "meta/episodes/chunk-000/file-000.parquet"
VIDEO = "videos/observation.images.{camera}/chunk-000/file-000.mp4"


def cached(name):
    return hf_hub_download(repo_id=REPO, filename=name, repo_type="dataset")


def prepare(out_dir="data/droid_lerobot", seed=42):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(cached(PARQUET)).to_pydict()
    eps = pq.read_table(cached(EPISODES)).to_pylist()
    n = len(rows["episode_index"])
    assert len(eps) == 50 and n == 9734, (len(eps), n)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(eps)).tolist()
    train_ids = sorted(perm[:40])
    val_ids = sorted(perm[40:])
    by_id = {int(e["episode_index"]): e for e in eps}
    assert len(by_id) == len(eps)
    for eid, ep in by_id.items():
        lo, hi = int(ep["dataset_from_index"]), int(ep["dataset_to_index"])
        assert hi - lo == int(ep["length"])
        assert all(int(x) == eid for x in rows["episode_index"][lo:hi])
        assert list(map(int, rows["frame_index"][lo:hi])) == list(range(hi-lo))

    train_indices = [i for eid in train_ids for i in range(
        int(by_id[eid]["dataset_from_index"]), int(by_id[eid]["dataset_to_index"]))]
    state = np.asarray([rows["observation.state"][i] for i in train_indices], dtype=np.float32)
    action = np.asarray([rows["action"][i] for i in train_indices], dtype=np.float32)
    assert state.shape[1] == action.shape[1] == 7
    state_mean, state_std = state.mean(0), state.std(0)
    action_mean, action_std = action[:, :6].mean(0), action[:, :6].std(0)
    state_std = np.maximum(state_std, 1e-6)
    action_std = np.maximum(action_std, 1e-6)
    meta = {
        "repo": REPO, "seed": seed, "fps": 10, "horizon": 50,
        "train_episodes": train_ids, "val_episodes": val_ids,
        "state_mean": state_mean.tolist(), "state_std": state_std.tolist(),
        "action_mean_first6": action_mean.tolist(), "action_std_first6": action_std.tolist(),
        "normalization": "state 7D z-score; action first 6D z-score; action gripper unchanged",
    }
    path = out / "metadata.json"
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved:", path)
    print("Train episodes:", len(train_ids), "frames:", len(train_indices))
    print("Val episodes:", len(val_ids), "frames:", n-len(train_indices))
    return path


def decode_rgb(path, timestamp, width=224, height=224):
    # Timestamp is global within the concatenated MP4, not episode-relative.
    proc = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-ss", f"{timestamp:.6f}", "-i", str(path),
        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    expected = width * height * 3
    if len(proc.stdout) != expected:
        raise RuntimeError(f"Expected {expected} bytes at {timestamp:.3f}s, got {len(proc.stdout)}")
    image = np.frombuffer(proc.stdout, dtype=np.uint8).copy().reshape(height, width, 3)
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


class DroidLeRobotDataset(Dataset):
    """Returns one sample, without batch dimension, matching LitePi0 input keys."""
    def __init__(self, split="train", out_dir="data/droid_lerobot", horizon=50):
        if split not in ("train", "val"):
            raise ValueError("split must be 'train' or 'val'")
        self.split, self.horizon = split, horizon
        self.meta = json.loads((Path(out_dir) / "metadata.json").read_text(encoding="utf-8"))
        self.data = pq.read_table(cached(PARQUET)).to_pydict()
        eps = pq.read_table(cached(EPISODES)).to_pylist()
        self.episodes = {int(e["episode_index"]): e for e in eps}
        ids = self.meta[f"{split}_episodes"]
        self.indices = [(eid, j) for eid in ids for j in range(int(self.episodes[eid]["length"]))]
        self.state_mean = np.asarray(self.meta["state_mean"], dtype=np.float32)
        self.state_std = np.asarray(self.meta["state_std"], dtype=np.float32)
        self.action_mean = np.asarray(self.meta["action_mean_first6"], dtype=np.float32)
        self.action_std = np.asarray(self.meta["action_std_first6"], dtype=np.float32)
        self.video_paths = {camera: cached(VIDEO.format(camera=camera)) for camera in ("exterior", "wrist")}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        eid, frame = self.indices[index]
        ep = self.episodes[eid]
        start = int(ep["dataset_from_index"])
        global_row = start + frame
        # Dataset videos are concatenated across episodes; the global frame index
        # maps to global MP4 time at 10 FPS. The episode metadata is checked too.
        row = {k: v[global_row] for k, v in self.data.items()}
        assert int(row["episode_index"]) == eid
        assert int(row["frame_index"]) == frame
        image = {}
        for camera, key in (("exterior", "base_0_rgb"), ("wrist", "left_wrist_0_rgb")):
            video_start = float(ep[f"videos/observation.images.{camera}/from_timestamp"])
            timestamp = video_start + frame / float(self.meta["fps"])
            # Check episode-relative and concatenated-video positions agree.
            assert abs(timestamp - global_row / float(self.meta["fps"])) < 0.051, (eid, frame, timestamp)
            image[key] = decode_rgb(self.video_paths[camera], timestamp)
        image["right_wrist_0_rgb"] = torch.zeros(3, 224, 224, dtype=torch.uint8)
        state = torch.zeros(32, dtype=torch.float32)
        state[:7] = torch.from_numpy((np.asarray(row["observation.state"], dtype=np.float32) - self.state_mean) / self.state_std)
        actions = torch.zeros(self.horizon, 32, dtype=torch.float32)
        mask = torch.zeros(self.horizon, 32, dtype=torch.bool)
        available = min(self.horizon, int(ep["length"]) - frame)
        for t in range(available):
            a = np.asarray(self.data["action"][global_row+t], dtype=np.float32).copy()
            a[:6] = (a[:6] - self.action_mean) / self.action_std
            actions[t, :7] = torch.from_numpy(a)
            mask[t, :7] = True
        return {
            "observation": {
                "image": image,
                "image_mask": {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False},
                "state": state,
                "prompt": ep["tasks"][0],
            },
            "actions": actions,
            "action_mask": mask,
            "episode_index": eid,
            "frame_index": frame,
        }


def check(out_dir):
    train = DroidLeRobotDataset("train", out_dir)
    val = DroidLeRobotDataset("val", out_dir)
    assert set(train.meta["train_episodes"]).isdisjoint(val.meta["val_episodes"])
    print("Train samples:", len(train), "Val samples:", len(val))
    for ds in (train, val):
        for i in (0, len(ds)-1):
            x = ds[i]
            assert x["actions"].shape == (50, 32)
            assert x["action_mask"].shape == (50, 32)
            assert x["observation"]["state"].shape == (32,)
            assert all(v.shape == (3, 224, 224) for v in x["observation"]["image"].values())
            assert torch.isfinite(x["actions"]).all() and torch.isfinite(x["observation"]["state"]).all()
            valid_steps = min(50, ds.episodes[x["episode_index"]]["length"] - x["frame_index"])
            assert int(x["action_mask"].sum()) == valid_steps * 7
            print(ds.split, "episode", x["episode_index"], "frame", x["frame_index"], "valid steps", valid_steps, "PASS")
    print("DROID dataset check: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out-dir", default="data/droid_lerobot")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (args.prepare or args.check):
        parser.error("Specify --prepare and/or --check")
    if args.prepare:
        prepare(args.out_dir, args.seed)
    if args.check:
        check(args.out_dir)
