
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
import subprocess


REPO = "jellyho/droid_pnp_carrot_lerobot"
HORIZON = 50


def download(filename):
    return hf_hub_download(
        repo_id=REPO,
        filename=filename,
        repo_type="dataset",
        local_files_only=True,
    )


def read_frame(video_path, timestamp):
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", str(timestamp),
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=True,
    )

    frame = np.frombuffer(
        result.stdout, dtype=np.uint8
    ).reshape(224, 224, 3)

    return torch.from_numpy(
        frame.copy()
    ).permute(2, 0, 1)


def pad_vector(values, size=32):
    result = torch.zeros(size, dtype=torch.float32)
    result[:len(values)] = torch.as_tensor(
        values, dtype=torch.float32
    )
    return result


def main():
    data_path = download(
        "data/chunk-000/file-000.parquet"
    )
    episodes_path = download(
        "meta/episodes/chunk-000/file-000.parquet"
    )

    table = pq.read_table(data_path)
    episodes = pq.read_table(episodes_path)

    episode = episodes.slice(0, 1).to_pylist()[0]

    start = episode["dataset_from_index"]
    end = episode["dataset_to_index"]

    rows = table.slice(start, end - start).to_pylist()

    assert len(rows) == episode["length"]
    assert all(r["episode_index"] == 0 for r in rows)

    first = rows[0]

    images = {}
    for camera, key in [
        ("exterior", "base_0_rgb"),
        ("wrist", "left_wrist_0_rgb"),
    ]:
        video_path = download(
            f"videos/observation.images.{camera}/"
            "chunk-000/file-000.mp4"
        )

        timestamp = episode[
            f"videos/observation.images.{camera}"
            "/from_timestamp"
        ] + first["timestamp"]

        images[key] = read_frame(
            video_path, timestamp
        )

    images["right_wrist_0_rgb"] = torch.zeros(
        3, 224, 224, dtype=torch.uint8
    )

    state = pad_vector(first["observation.state"])

    actions = torch.zeros(
        HORIZON, 32, dtype=torch.float32
    )
    action_mask = torch.zeros(
        HORIZON, 32, dtype=torch.bool
    )

    for t, row in enumerate(rows[:HORIZON]):
        actions[t, :7] = torch.tensor(
            row["action"], dtype=torch.float32
        )
        action_mask[t, :7] = True

    sample = {
        "observation": {
            "image": images,
            "image_mask": {
                "base_0_rgb": True,
                "left_wrist_0_rgb": True,
                "right_wrist_0_rgb": False,
            },
            "state": state,
            "prompt": episode["tasks"][0],
        },
        "actions": actions,
        "action_mask": action_mask,
    }

    output = Path("data/droid_lerobot_test")
    output.mkdir(parents=True, exist_ok=True)

    torch.save(sample, output / "episode_0_frame_0.pt")

    print("Episode:", episode["episode_index"])
    print("Prompt:", sample["observation"]["prompt"])
    print("State:", state.shape)
    print("Actions:", actions.shape)
    print("Action mask:", action_mask.shape)

    for key, value in images.items():
        print(
            key, value.shape, value.dtype,
            "range:", int(value.min()), int(value.max())
        )

    print("Valid action elements:", action_mask.sum().item())
    print("Saved:", output / "episode_0_frame_0.pt")


if __name__ == "__main__":
    main()