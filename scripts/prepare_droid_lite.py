
#!/usr/bin/env python3
"""
Prepare DROID TFDS/RLDS episodes for Lite-Pi0.5.

Input:
    A TFDS dataset containing RLDS episodes with "steps".

Output:
    output_dir/
        train/sample_XXXXXXXX.pt
        val/sample_XXXXXXXX.pt
        normalization_stats.json
        preprocessing_manifest.json

Each .pt sample contains:
    {
        "observation": {
            "image": {
                "base_0_rgb": Tensor[3,H,W],
                "left_wrist_0_rgb": Tensor[3,H,W],
                "right_wrist_0_rgb": Tensor[3,H,W],
            },
            "image_mask": {
                "base_0_rgb": bool,
                "left_wrist_0_rgb": bool,
                "right_wrist_0_rgb": bool,
            },
            "prompt": str,
            "state": Tensor[state_dim],
        },
        "actions": Tensor[horizon, action_dim],
        "action_mask": Tensor[horizon, action_dim],
    }

Design:
    - Episode-level train/validation split
    - No future observations in a sample
    - Action chunks padded at episode boundaries
    - Statistics fitted using training episodes only
    - Z-score normalization of real dimensions
    - Zero padding after normalization
    - Explicit field mappings for different DROID schemas

Dependencies:
    pip install tensorflow tensorflow-datasets pillow numpy torch

This is a TFDS/RLDS adapter, not a universal DROID reader.

IMPORTANT:
    Field mappings, action conventions, camera identities,
    language availability and robot state dimensions must
    be verified against the actual dataset version.

    Do not deploy resulting actions on a robot without
    confirming units, frames, gripper conventions and
    robot-specific safety constraints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

import numpy as np
import torch
from PIL import Image


CAMERA_NAMES = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


@dataclass
class PrepareConfig:
    dataset: str
    tfds_data_dir: str | None
    tfds_split: str
    output_dir: str

    base_camera_key: str
    left_wrist_camera_key: str
    right_wrist_camera_key: str

    state_key: str
    action_key: str
    language_key: str

    state_dim: int
    action_dim: int
    action_horizon: int

    image_size: int
    stride: int
    val_fraction: float
    seed: int

    max_episodes: int
    max_train_samples: int
    max_val_samples: int

    default_prompt: str
    normalization_epsilon: float
    overwrite: bool


def get_nested(
    data: Mapping[str, Any],
    path: str,
    default: Any = None,
) -> Any:
    """
    Access a nested dictionary using dot-separated keys.

    Example:
        observation.cartesian_position
        observation.exterior_image_1_left
    """
    if not path:
        return default

    current: Any = data

    for part in path.split("."):
        if not isinstance(current, Mapping):
            return default

        if part not in current:
            return default

        current = current[part]

    return current


def decode_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, bytes):
        return value.decode(
            "utf-8",
            errors="replace",
        ).strip()

    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""

        if value.ndim == 0:
            return decode_text(value.item())

        return decode_text(value.reshape(-1)[0])

    return str(value).strip()


def numeric_vector(
    value: Any,
    field_name: str,
) -> np.ndarray:
    """
    Convert a numeric state/action field to 1-D float32.

    The input must already represent the desired robot
    state or action vector. Arbitrary dictionaries are
    deliberately not flattened automatically.
    """
    if value is None:
        raise KeyError(
            f"Missing required field: {field_name}"
        )

    array = np.asarray(value)

    if array.dtype.kind not in ("f", "i", "u", "b"):
        raise TypeError(
            f"{field_name} must be numeric, "
            f"received dtype={array.dtype}"
        )

    array = array.astype(
        np.float32,
        copy=False,
    ).reshape(-1)

    if array.size == 0:
        raise ValueError(
            f"{field_name} is empty."
        )

    if not np.isfinite(array).all():
        raise ValueError(
            f"{field_name} contains NaN or infinity."
        )

    return array


def to_uint8_image(value: Any) -> np.ndarray:
    """
    Convert an RGB-like image to uint8 HWC.

    Accepts:
        HWC RGB/RGBA/grayscale
        CHW RGB/RGBA/grayscale

    Float images must be in [0,1] or [0,255].
    """
    array = np.asarray(value)

    if array.ndim == 2:
        array = array[..., None]

    if array.ndim != 3:
        raise ValueError(
            "Image must have 2 or 3 dimensions, "
            f"got {array.shape}."
        )

    if (
        array.shape[0] in (1, 3, 4)
        and array.shape[-1] not in (1, 3, 4)
    ):
        array = np.transpose(
            array,
            (1, 2, 0),
        )

    if array.shape[-1] not in (1, 3, 4):
        raise ValueError(
            f"Unsupported image shape: {array.shape}"
        )

    if array.dtype != np.uint8:
        array = array.astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(array).all():
            raise ValueError(
                "Image contains NaN or infinity."
            )

        minimum = float(array.min())
        maximum = float(array.max())

        if minimum < 0:
            raise ValueError(
                "Negative image pixel values."
            )

        if maximum <= 1.0:
            array = array * 255.0

        elif maximum > 255.0:
            raise ValueError(
                "Image values exceed 255."
            )

        array = np.clip(
            array,
            0,
            255,
        ).astype(np.uint8)

    if array.shape[-1] == 1:
        array = np.repeat(
            array,
            3,
            axis=-1,
        )

    elif array.shape[-1] == 4:
        array = array[..., :3]

    return np.ascontiguousarray(array)


def resize_image(
    value: Any,
    image_size: int,
) -> torch.Tensor:
    array = to_uint8_image(value)

    image = Image.fromarray(
        array,
        mode="RGB",
    )

    image = image.resize(
        (image_size, image_size),
        resample=Image.Resampling.BILINEAR,
    )

    array = np.asarray(
        image,
        dtype=np.uint8,
    ).copy()

    return torch.from_numpy(
        array
    ).permute(2, 0, 1).contiguous()


def empty_image(
    image_size: int,
) -> torch.Tensor:
    return torch.zeros(
        3,
        image_size,
        image_size,
        dtype=torch.uint8,
    )


def pad_vector(
    vector: np.ndarray,
    target_dim: int,
    name: str,
) -> np.ndarray:
    if vector.size > target_dim:
        raise ValueError(
            f"{name} has {vector.size} dimensions, "
            f"but target dimension is {target_dim}."
        )

    result = np.zeros(
        target_dim,
        dtype=np.float32,
    )

    result[:vector.size] = vector

    return result


class RunningVectorStats:
    """
    Online mean and population variance for fixed-size
    vectors, using batch-combinable Welford updates.
    """

    def __init__(self) -> None:
        self.count = 0
        self.dimension: int | None = None
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None

    def update(self, values: np.ndarray) -> None:
        vector = np.asarray(
            values,
            dtype=np.float64,
        ).reshape(-1)

        if not np.isfinite(vector).all():
            raise ValueError(
                "Non-finite values in statistics."
            )

        if self.dimension is None:
            self.dimension = vector.size
            self.mean = np.zeros_like(vector)
            self.m2 = np.zeros_like(vector)

        if vector.size != self.dimension:
            raise ValueError(
                "Inconsistent vector dimension: "
                f"expected {self.dimension}, "
                f"received {vector.size}."
            )

        self.count += 1

        delta = vector - self.mean
        self.mean += delta / self.count
        delta2 = vector - self.mean
        self.m2 += delta * delta2

    def finalize(
        self,
        epsilon: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.count == 0:
            raise RuntimeError(
                "Cannot finalize empty statistics."
            )

        variance = self.m2 / self.count

        std = np.sqrt(
            np.maximum(variance, 0.0)
        )

        std = np.maximum(std, epsilon)

        return (
            self.mean.astype(np.float32),
            std.astype(np.float32),
        )


def normalize_and_pad(
    vector: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    target_dim: int,
) -> torch.Tensor:
    """
    Normalize real dimensions, then pad with zeros.

    Padded dimensions represent normalized zero and
    are not included in the normalization statistics.
    """
    if vector.size != mean.size:
        raise ValueError(
            "Vector dimension differs from statistics."
        )

    normalized = (
        vector - mean
    ) / std

    padded = pad_vector(
        normalized.astype(np.float32),
        target_dim,
        "normalized vector",
    )

    return torch.from_numpy(padded)


def episode_is_validation(
    episode_index: int,
    seed: int,
    val_fraction: float,
) -> bool:
    """
    Stable episode-level split independent of Python's
    randomized hash seed.
    """
    key = (
        f"{seed}:episode:{episode_index}"
    ).encode("utf-8")

    digest = hashlib.sha256(key).digest()

    value = int.from_bytes(
        digest[:8],
        "big",
    ) / float(2 ** 64)

    return value < val_fraction


def load_tfds_episodes(
    config: PrepareConfig,
) -> Iterator[Mapping[str, Any]]:
    """
    Stream RLDS episodes using TensorFlow Datasets.

    TFDS may need internet access the first time
    the dataset is prepared.
    """
    try:
        import tensorflow_datasets as tfds
    except ImportError as error:
        raise ImportError(
            "Install tensorflow-datasets and tensorflow."
        ) from error

    dataset = tfds.load(
        config.dataset,
        split=config.tfds_split,
        data_dir=config.tfds_data_dir,
        shuffle_files=False,
    )

    for episode in tfds.as_numpy(dataset):
        if not isinstance(episode, Mapping):
            raise TypeError(
                "Expected RLDS episode dictionary."
            )

        yield episode


def extract_episode(
    episode: Mapping[str, Any],
    config: PrepareConfig,
) -> list[dict[str, Any]]:
    """
    Materialize one episode in memory.

    This avoids loading the entire DROID dataset
    into RAM while allowing future action chunks.
    """
    steps = episode.get("steps")

    if steps is None:
        raise KeyError(
            "RLDS episode is missing 'steps'."
        )

    episode_prompt = decode_text(
        get_nested(
            episode,
            config.language_key,
        )
    )

    camera_paths = {
        "base_0_rgb": config.base_camera_key,
        "left_wrist_0_rgb": (
            config.left_wrist_camera_key
        ),
        "right_wrist_0_rgb": (
            config.right_wrist_camera_key
        ),
    }

    extracted = []

    for step in steps:
        if not isinstance(step, Mapping):
            raise TypeError(
                "RLDS step must be a dictionary."
            )

        state = numeric_vector(
            get_nested(step, config.state_key),
            config.state_key,
        )

        action = numeric_vector(
            get_nested(step, config.action_key),
            config.action_key,
        )

        if state.size > config.state_dim:
            raise ValueError(
                f"Raw state_dim={state.size} exceeds "
                f"configured state_dim={config.state_dim}."
            )

        if action.size > config.action_dim:
            raise ValueError(
                f"Raw action_dim={action.size} exceeds "
                f"configured action_dim={config.action_dim}."
            )

        prompt = decode_text(
            get_nested(
                step,
                config.language_key,
            )
        )

        if not prompt:
            prompt = episode_prompt

        if not prompt:
            prompt = config.default_prompt

        extracted.append(
            {
                "step": step,
                "state": state,
                "action": action,
                "prompt": prompt,
                "camera_paths": camera_paths,
            }
        )

    if extracted:
        state_dims = {
            item["state"].size
            for item in extracted
        }

        action_dims = {
            item["action"].size
            for item in extracted
        }

        if len(state_dims) != 1:
            raise ValueError(
                "State dimensions vary within episode."
            )

        if len(action_dims) != 1:
            raise ValueError(
                "Action dimensions vary within episode."
            )

    return extracted


def extract_camera_images(
    item: Mapping[str, Any],
    config: PrepareConfig,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, bool],
]:
    images = {}
    masks = {}

    step = item["step"]

    for name, path in item["camera_paths"].items():
        value = get_nested(
            step,
            path,
        )

        if value is None:
            images[name] = empty_image(
                config.image_size
            )
            masks[name] = False

        else:
            images[name] = resize_image(
                value,
                config.image_size,
            )
            masks[name] = True

    if not any(masks.values()):
        raise ValueError(
            "No configured camera fields were found "
            "in this observation."
        )

    return images, masks


def build_action_chunk(
    episode: list[dict[str, Any]],
    start_index: int,
    config: PrepareConfig,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create a future action chunk starting at start_index.

    At the episode boundary:
        - Remaining action values are zero.
        - Remaining action mask values are False.

    All action dimensions beyond the raw action size
    are also masked False.
    """
    actions = torch.zeros(
        config.action_horizon,
        config.action_dim,
        dtype=torch.float32,
    )

    masks = torch.zeros(
        config.action_horizon,
        config.action_dim,
        dtype=torch.bool,
    )

    raw_action_dim = action_mean.size

    for offset in range(config.action_horizon):
        index = start_index + offset

        if index >= len(episode):
            break

        action = episode[index]["action"]

        if action.size != raw_action_dim:
            raise ValueError(
                "Action dimension differs from "
                "training statistics."
            )

        normalized = (
            action - action_mean
        ) / action_std

        actions[
            offset,
            :raw_action_dim,
        ] = torch.from_numpy(
            normalized.astype(np.float32)
        )

        masks[
            offset,
            :raw_action_dim,
        ] = True

    return actions, masks


def write_episode_samples(
    episode: list[dict[str, Any]],
    output_dir: Path,
    split: str,
    start_sample_id: int,
    config: PrepareConfig,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> int:
    """
    Write samples for one episode.

    Returns the number of saved samples.
    """
    split_dir = output_dir / split

    split_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved = 0

    for step_index in range(
        0,
        len(episode),
        config.stride,
    ):
        item = episode[step_index]

        images, image_masks = extract_camera_images(
            item,
            config,
        )

        state = normalize_and_pad(
            item["state"],
            state_mean,
            state_std,
            config.state_dim,
        )

        actions, action_mask = build_action_chunk(
            episode,
            step_index,
            config,
            action_mean,
            action_std,
        )

        sample = {
            "observation": {
                "image": images,
                "image_mask": image_masks,
                "prompt": item["prompt"],
                "state": state,
            },
            "actions": actions,
            "action_mask": action_mask,
        }

        sample_id = start_sample_id + saved

        destination = split_dir / (
            f"sample_{sample_id:08d}.pt"
        )

        if destination.exists() and not config.overwrite:
            raise FileExistsError(
                f"Output already exists: {destination}"
            )

        torch.save(
            sample,
            destination,
        )

        saved += 1

    return saved


def collect_training_statistics(
    config: PrepareConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, int],
]:
    """
    First pass: collect statistics from training episodes.

    Validation episodes never contribute to statistics.

    This pass scans state/action vectors only.
    Images are not decoded into PIL or resized.
    """
    state_stats = RunningVectorStats()
    action_stats = RunningVectorStats()

    episode_counts = {
        "train": 0,
        "val": 0,
    }

    total_steps = 0

    for episode_index, episode in enumerate(
        load_tfds_episodes(config)
    ):
        if (
            config.max_episodes > 0
            and episode_index >= config.max_episodes
        ):
            break

        split = (
            "val"
            if episode_is_validation(
                episode_index,
                config.seed,
                config.val_fraction,
            )
            else "train"
        )

        episode_counts[split] += 1

        if split != "train":
            continue

        for step in episode["steps"]:
            state = numeric_vector(
                get_nested(
                    step,
                    config.state_key,
                ),
                config.state_key,
            )

            action = numeric_vector(
                get_nested(
                    step,
                    config.action_key,
                ),
                config.action_key,
            )

            if state.size > config.state_dim:
                raise ValueError(
                    "State dimension exceeds --state-dim."
                )

            if action.size > config.action_dim:
                raise ValueError(
                    "Action dimension exceeds --action-dim."
                )

            state_stats.update(state)
            action_stats.update(action)
            total_steps += 1

        if (episode_index + 1) % 100 == 0:
            print(
                f"[statistics] episodes={episode_index + 1}, "
                f"train_steps={total_steps}",
                flush=True,
            )

    state_mean, state_std = state_stats.finalize(
        config.normalization_epsilon
    )

    action_mean, action_std = action_stats.finalize(
        config.normalization_epsilon
    )

    return (
        state_mean,
        state_std,
        action_mean,
        action_std,
        {
            **episode_counts,
            "train_steps": total_steps,
            "raw_state_dim": state_stats.dimension,
            "raw_action_dim": action_stats.dimension,
        },
    )


def save_statistics(
    output_dir: Path,
    config: PrepareConfig,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> Path:
    """
    Save padded statistics for the inference policy.

    For padded dimensions:
        mean = 0
        std = 1

    This is compatible with ActionNormalizer.from_json().
    """
    state_mean_padded = pad_vector(
        state_mean,
        config.state_dim,
        "state mean",
    )

    state_std_padded = np.ones(
        config.state_dim,
        dtype=np.float32,
    )

    state_std_padded[:state_std.size] = state_std

    action_mean_padded = pad_vector(
        action_mean,
        config.action_dim,
        "action mean",
    )

    action_std_padded = np.ones(
        config.action_dim,
        dtype=np.float32,
    )

    action_std_padded[:action_std.size] = action_std

    stats = {
        "normalization_type": "zscore",
        "state_mean": state_mean_padded.tolist(),
        "state_std": state_std_padded.tolist(),
        "action_mean": action_mean_padded.tolist(),
        "action_std": action_std_padded.tolist(),
        "raw_state_dim": int(state_mean.size),
        "raw_action_dim": int(action_mean.size),
        "padded_state_dim": config.state_dim,
        "padded_action_dim": config.action_dim,
        "epsilon": config.normalization_epsilon,
    }

    path = output_dir / "normalization_stats.json"

    path.write_text(
        json.dumps(
            stats,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return path


def convert_dataset(
    config: PrepareConfig,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
) -> dict[str, int]:
    """
    Second pass: convert and save episode samples.

    Each episode is assigned to exactly one split.
    """
    output_dir = Path(config.output_dir)

    counts = {
        "train_samples": 0,
        "val_samples": 0,
        "train_episodes": 0,
        "val_episodes": 0,
        "skipped_episodes": 0,
    }

    for episode_index, episode in enumerate(
        load_tfds_episodes(config)
    ):
        if (
            config.max_episodes > 0
            and episode_index >= config.max_episodes
        ):
            break

        split = (
            "val"
            if episode_is_validation(
                episode_index,
                config.seed,
                config.val_fraction,
            )
            else "train"
        )

        limit = (
            config.max_train_samples
            if split == "train"
            else config.max_val_samples
        )

        count_key = f"{split}_samples"
        episode_key = f"{split}_episodes"

        if (
            limit > 0
            and counts[count_key] >= limit
        ):
            continue

        extracted = extract_episode(
            episode,
            config,
        )

        if not extracted:
            counts["skipped_episodes"] += 1
            continue

        # A limit must not silently truncate an episode
        # when that would produce a misleading partial
        # action-chunk distribution.
        estimated_samples = math.ceil(
            len(extracted) / config.stride
        )

        if (
            limit > 0
            and counts[count_key] + estimated_samples > limit
        ):
            counts["skipped_episodes"] += 1
            continue

        saved = write_episode_samples(
            episode=extracted,
            output_dir=output_dir,
            split=split,
            start_sample_id=counts[count_key],
            config=config,
            state_mean=state_mean,
            state_std=state_std,
            action_mean=action_mean,
            action_std=action_std,
        )

        counts[count_key] += saved
        counts[episode_key] += 1

        if (episode_index + 1) % 10 == 0:
            print(
                f"[conversion] episodes={episode_index + 1} "
                f"train={counts['train_samples']} "
                f"val={counts['val_samples']}",
                flush=True,
            )

    return counts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert DROID TFDS/RLDS into "
            "Lite-Pi0.5 .pt samples."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="droid",
    )

    parser.add_argument(
        "--tfds-data-dir",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--tfds-split",
        type=str,
        default="train",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/droid_preprocessed",
    )

    # These are example mappings for a common
    # DROID-style RLDS observation layout.
    # Verify them against your actual dataset.
    parser.add_argument(
        "--base-camera-key",
        type=str,
        default="observation.exterior_image_1_left",
    )

    parser.add_argument(
        "--left-wrist-camera-key",
        type=str,
        default="observation.wrist_image_left",
    )

    parser.add_argument(
        "--right-wrist-camera-key",
        type=str,
        default="observation.exterior_image_2_left",
    )

    parser.add_argument(
        "--state-key",
        type=str,
        default="observation.cartesian_position",
    )

    parser.add_argument(
        "--action-key",
        type=str,
        default="action",
    )

    parser.add_argument(
        "--language-key",
        type=str,
        default="language_instruction",
    )

    parser.add_argument(
        "--state-dim",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--action-dim",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--action-horizon",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="0 means all episodes.",
    )

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="0 means unlimited.",
    )

    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=0,
        help="0 means unlimited.",
    )

    parser.add_argument(
        "--default-prompt",
        type=str,
        default="Perform the manipulation task.",
    )

    parser.add_argument(
        "--normalization-epsilon",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    config = PrepareConfig(
        dataset=args.dataset,
        tfds_data_dir=args.tfds_data_dir,
        tfds_split=args.tfds_split,
        output_dir=args.output_dir,
        base_camera_key=args.base_camera_key,
        left_wrist_camera_key=args.left_wrist_camera_key,
        right_wrist_camera_key=(
            args.right_wrist_camera_key
        ),
        state_key=args.state_key,
        action_key=args.action_key,
        language_key=args.language_key,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        image_size=args.image_size,
        stride=args.stride,
        val_fraction=args.val_fraction,
        seed=args.seed,
        max_episodes=args.max_episodes,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        default_prompt=args.default_prompt,
        normalization_epsilon=(
            args.normalization_epsilon
        ),
        overwrite=args.overwrite,
    )

    if config.state_dim <= 0:
        raise ValueError(
            "state-dim must be positive."
        )

    if config.action_dim <= 0:
        raise ValueError(
            "action-dim must be positive."
        )

    if config.action_horizon <= 0:
        raise ValueError(
            "action-horizon must be positive."
        )

    if config.image_size <= 0:
        raise ValueError(
            "image-size must be positive."
        )

    if config.stride <= 0:
        raise ValueError(
            "stride must be positive."
        )

    if not (0.0 <= config.val_fraction < 1.0):
        raise ValueError(
            "val-fraction must be in [0, 1)."
        )

    if config.normalization_epsilon <= 0:
        raise ValueError(
            "normalization-epsilon must be positive."
        )

    output_dir = Path(config.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Pass 1/2: collecting training statistics...",
        flush=True,
    )

    (
        state_mean,
        state_std,
        action_mean,
        action_std,
        statistics_info,
    ) = collect_training_statistics(config)

    print(
        "Training statistics:",
        statistics_info,
        flush=True,
    )

    stats_path = save_statistics(
        output_dir=output_dir,
        config=config,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )

    print(
        f"Statistics saved: {stats_path}",
        flush=True,
    )

    print(
        "Pass 2/2: writing preprocessed samples...",
        flush=True,
    )

    conversion_info = convert_dataset(
        config=config,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )

    manifest = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "config": asdict(config),
        "statistics": statistics_info,
        "conversion": conversion_info,
        "normalization": "zscore",
        "episode_level_split": True,
        "action_chunk_padding": "zero",
        "action_mask_for_padding": False,
        "image_format": "uint8_chw",
        "image_size": config.image_size,
    }

    manifest_path = (
        output_dir / "preprocessing_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        "\nDROID preprocessing completed.",
        flush=True,
    )

    print(
        json.dumps(
            conversion_info,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(
        f"Output directory: {output_dir.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
