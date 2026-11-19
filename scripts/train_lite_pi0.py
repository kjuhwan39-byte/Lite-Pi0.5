
#!/usr/bin/env python3
"""
Lite-Pi0.5 training script.

Input:
    Preprocessed DROID samples stored as .pt files.

Each sample:
    {
        "observation": {
            "image": {
                "base_0_rgb": Tensor[C,H,W],
                "left_wrist_0_rgb": Tensor[C,H,W],
                "right_wrist_0_rgb": Tensor[C,H,W],
            },
            "image_mask": {
                "base_0_rgb": bool,
                "left_wrist_0_rgb": bool,
                "right_wrist_0_rgb": bool,
            },
            "prompt": str,
            "state": Tensor[state_dim],
        },
        "actions": Tensor[action_horizon, action_dim],
        "action_mask": Tensor[action_horizon, action_dim],  # optional
    }

IMPORTANT:
    States and actions must already use the same
    normalization and padding conventions as OpenPI.

    This script does not convert raw DROID TFRecords
    into the sample format above.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)
from openpi.models_pytorch.runtime_logger import RuntimeLogger


CAMERA_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_sample(path: Path) -> dict[str, Any]:
    # weights_only=True restricts the serialized content
    # to supported safe types such as tensors and primitives.
    sample = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(sample, dict):
        raise TypeError(
            f"{path}: expected a dictionary."
        )

    if "observation" not in sample:
        raise KeyError(
            f"{path}: missing observation."
        )

    if "actions" not in sample:
        raise KeyError(
            f"{path}: missing actions."
        )

    return sample


class PreprocessedDroidDataset(Dataset):
    """
    Dataset of normalized DROID samples.

    This is an intermediate training format, not a
    replacement for OpenPI's native DROID data pipeline.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

        self.files = sorted(
            self.root.rglob("*.pt")
        )

        if not self.files:
            raise RuntimeError(
                f"No .pt samples found in {self.root}"
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return load_sample(self.files[index])


def collate_droid(
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Collate preprocessed samples into a model batch.

    All samples must have the same action dimensions
    and the same camera tensor shape for each camera.
    """

    if not samples:
        raise ValueError("Cannot collate an empty batch.")

    images: dict[str, Tensor] = {}
    image_masks: dict[str, Tensor] = {}

    for key in CAMERA_KEYS:
        camera_images = []
        camera_masks = []

        for sample in samples:
            observation = sample["observation"]
            image_dict = observation["image"]

            if key not in image_dict:
                raise KeyError(
                    f"Missing camera '{key}'. "
                    "Preprocessing must supply all cameras, "
                    "using a placeholder image and False mask "
                    "for unavailable cameras."
                )

            image = torch.as_tensor(
                image_dict[key]
            )

            if image.ndim != 3:
                raise ValueError(
                    f"Camera {key} must be [C,H,W]."
                )

            camera_images.append(image)

            mask = observation.get(
                "image_mask", {}
            ).get(key, True)

            camera_masks.append(bool(mask))

        images[key] = torch.stack(
            camera_images,
            dim=0,
        )

        image_masks[key] = torch.tensor(
            camera_masks,
            dtype=torch.bool,
        )

    states = torch.stack(
        [
            torch.as_tensor(
                sample["observation"]["state"],
                dtype=torch.float32,
            )
            for sample in samples
        ],
        dim=0,
    )

    actions = torch.stack(
        [
            torch.as_tensor(
                sample["actions"],
                dtype=torch.float32,
            )
            for sample in samples
        ],
        dim=0,
    )

    action_masks = torch.stack(
        [
            torch.as_tensor(
                sample.get(
                    "action_mask",
                    torch.ones_like(
                        torch.as_tensor(
                            sample["actions"]
                        ),
                        dtype=torch.bool,
                    ),
                ),
                dtype=torch.bool,
            )
            for sample in samples
        ],
        dim=0,
    )

    prompts = [
        str(sample["observation"]["prompt"])
        for sample in samples
    ]

    return {
        "observation": {
            "image": images,
            "image_mask": image_masks,
            "prompt": prompts,
            "state": states,
        },
        "actions": actions,
        "action_mask": action_masks,
    }



def make_dataloader(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> DataLoader:
    from prepare_droid_lerobot import DroidLeRobotDataset

    dataset = DroidLeRobotDataset(
        split="train",
        out_dir=data_dir,
        horizon=50,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
        generator=generator,
    )


def append_metrics(
    path: Path,
    record: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "timestamp",
        "experiment_id",
        "epoch",
        "step",
        "optimizer_step",
        "loss",
        "learning_rate",
        "step_sec",
        "peak_gpu_memory_mb",
    ]

    exists = (
        path.exists()
        and path.stat().st_size > 0
    )

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        if not exists:
            writer.writeheader()

        writer.writerow(record)


def save_checkpoint(
    output_dir: Path,
    model: LitePi0,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    optimizer_step: int,
    config: LitePi0Config,
) -> Path:
    """
    Save trainable model parameters and optimizer state.

    Frozen pretrained VLM weights are not duplicated.
    The original model checkpoint must remain accessible
    when restoring this checkpoint.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    state = model.state_dict()

    trainable_state = {
        name: tensor.detach().cpu()
        for name, tensor in state.items()
        if name in trainable_names
    }

    checkpoint = {
        "model": trainable_state,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "optimizer_step": optimizer_step,
        "config": asdict(config),
        "torch_rng_state": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = (
            torch.cuda.get_rng_state_all()
        )

    path = output_dir / (
        f"checkpoint_step_{step:08d}.pt"
    )

    temp_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)
    temp_path.replace(path)

    return path


def restore_checkpoint(
    path: str | Path,
    model: LitePi0,
    optimizer: torch.optim.Optimizer,
) -> tuple[int, int, int]:
    """
    Restore model and optimizer.

    Checkpoint loading should only be performed on
    files produced by a trusted training environment.
    """

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"]
    )

    if (
        torch.cuda.is_available()
        and "cuda_rng_state" in checkpoint
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state"]
        )

    return (
        int(checkpoint["epoch"]),
        int(checkpoint["step"]),
        int(checkpoint["optimizer_step"]),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Lite-Pi0.5 on preprocessed DROID."
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/lite_pi05",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--model-id",
        type=str,
        default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    )
    parser.add_argument(
        "--layers",
        type=int,
        choices=[16, 24, 32],
        default=16,
    )
    parser.add_argument(
        "--visual-tokens",
        type=int,
        choices=[64, 128, 256],
        default=64,
    )
    parser.add_argument(
        "--token-strategy",
        type=str,
        choices=["uniform", "learned"],
        default="uniform",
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
        "--batch-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="0 means no training-step limit.",
    )
    parser.add_argument(
        "--flow-steps",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--freeze-vlm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")

    if args.grad_accum <= 0:
        raise ValueError("grad-accum must be positive.")

    if args.epochs <= 0:
        raise ValueError("epochs must be positive.")

    if args.save_every <= 0 or args.log_every <= 0:
        raise ValueError(
            "save-every and log-every must be positive."
        )

    seed_everything(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    experiment_id = (
        args.experiment_id
        or datetime.now().strftime(
            "lite_pi05_%Y%m%d_%H%M%S"
        )
    )

    output_dir = Path(args.output_dir) / experiment_id
    log_dir = Path(args.log_dir) / experiment_id

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = LitePi0Config(
        model_id=args.model_id,
        num_hidden_layers=args.layers,
        visual_tokens=args.visual_tokens,
        token_strategy=args.token_strategy,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        freeze_vlm=args.freeze_vlm,
        flow_steps=args.flow_steps,
        gradient_checkpointing=(
            args.gradient_checkpointing
        ),
        enable_runtime_logging=False,

        expert_variant="gemma_300m",
        vlm_dtype="bfloat16",
    )

    (output_dir / "config.json").write_text(
        json.dumps(
            asdict(config),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    logger = RuntimeLogger(
        log_dir=log_dir,
        filename="runtime_log.csv",
        experiment_id=experiment_id,
        device=device,
        layer_count=args.layers,
        visual_token_count=args.visual_tokens,
        batch_size=args.batch_size,
        flow_steps=args.flow_steps,
    )

    status = "ok"
    model = None

    try:
        with logger.measure(
            "setup",
            "dataset_initialization",
        ):
            dataloader = make_dataloader(
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
            )

        with logger.measure(
            "setup",
            "model_initialization",
        ):
            model = LitePi0(
                config=config,
                runtime_logger=logger,
            )
            model.to(device)

        print(
            "Model parameters:",
            model.parameter_report(),
        )

        with logger.measure(
            "setup",
            "optimizer_initialization",
        ):
            trainable_parameters = [
                parameter
                for parameter in model.parameters()
                if parameter.requires_grad
            ]

            optimizer = torch.optim.AdamW(
                trainable_parameters,
                lr=args.lr,
                weight_decay=args.weight_decay,
            )

        start_epoch = 0
        global_step = 0
        optimizer_step = 0

        if args.resume is not None:
            with logger.measure(
                "setup",
                "checkpoint_restore",
            ):
                (
                    start_epoch,
                    global_step,
                    optimizer_step,
                ) = restore_checkpoint(
                    args.resume,
                    model,
                    optimizer,
                )

            # warm Resume:
            # Preserve model/optimizer/step counters,
            # but restart the data epoch from the beginning
            start_epoch = 0

            print(
                f"Warm resume from step {global_step}."
                f"Restarting data epoch at {start_epoch}.",
                flush=True,
            )

        model.train()
        optimizer.zero_grad(set_to_none=True)

        metrics_path = log_dir / "training_metrics.csv"

        accumulation_count = 0
        stop_training = False

        for epoch in range(start_epoch, args.epochs):
            epoch_start = time.perf_counter()

            iterator = iter(dataloader)

            while True:
                # Data loading includes waiting for workers
                # and collation, not only disk I/O.
                try:
                    with logger.measure(
                        "training",
                        "data_loading",
                        epoch=epoch,
                        step=global_step + 1,
                    ):
                        batch = next(iterator)

                except StopIteration:
                    break

                global_step += 1

                synchronize(device)
                step_start = time.perf_counter()

                actions = batch["actions"].to(
                    device=device,
                    non_blocking=True,
                )

                action_mask = batch[
                    "action_mask"
                ].to(
                    device=device,
                    non_blocking=True,
                )

                observation = batch["observation"]

                observation["state"] = (
                    observation["state"].to(
                        device=device,
                        non_blocking=True,
                    )
                )

                # Camera tensors remain on CPU because the
                # SmolVLM2 processor converts them to PIL.
                # The backbone moves processor outputs
                # to its model device internally.

                with logger.measure(
                    "training",
                    "forward",
                    epoch=epoch,
                    step=global_step,
                ):
                    result = model(
                        observation=observation,
                        actions=actions,
                        action_mask=action_mask,
                    )

                    loss = result.loss

                    # Scale each microbatch for accumulation.
                    scaled_loss = (
                        loss / args.grad_accum
                    )

                with logger.measure(
                    "training",
                    "backward",
                    epoch=epoch,
                    step=global_step,
                ):
                    scaled_loss.backward()

                accumulation_count += 1

                # Step after full accumulation, or flush
                # the final partial group at epoch end.
                is_last_batch = (
                    global_step % len(dataloader) == 0
                )

                should_update = (
                    accumulation_count >= args.grad_accum
                    or is_last_batch
                )

                if should_update:
                    with logger.measure(
                        "training",
                        "optimizer_step",
                        epoch=epoch,
                        step=global_step,
                    ):
                        # For the final incomplete group,
                        # correct the gradient scaling.
                        if accumulation_count < args.grad_accum:
                            correction = (
                                args.grad_accum
                                / accumulation_count
                            )

                            for parameter in trainable_parameters:
                                if parameter.grad is not None:
                                    parameter.grad.mul_(
                                        correction
                                    )

                        torch.nn.utils.clip_grad_norm_(
                            trainable_parameters,
                            max_norm=args.max_grad_norm,
                        )

                        optimizer.step()
                        optimizer.zero_grad(
                            set_to_none=True
                        )

                        optimizer_step += 1
                        accumulation_count = 0

                synchronize(device)
                step_sec = (
                    time.perf_counter() - step_start
                )

                if device.type == "cuda":
                    peak_mb = (
                        torch.cuda.max_memory_allocated(
                            device
                        ) / (1024 ** 2)
                    )
                else:
                    peak_mb = None

                if global_step % args.log_every == 0:
                    loss_value = float(
                        loss.detach().cpu()
                    )

                    append_metrics(
                        metrics_path,
                        {
                            "timestamp": (
                                datetime.now().isoformat()
                            ),
                            "experiment_id": experiment_id,
                            "epoch": epoch,
                            "step": global_step,
                            "optimizer_step": optimizer_step,
                            "loss": loss_value,
                            "learning_rate": (
                                optimizer.param_groups[0]["lr"]
                            ),
                            "step_sec": step_sec,
                            "peak_gpu_memory_mb": peak_mb,
                        },
                    )

                    print(
                        f"[epoch={epoch} "
                        f"step={global_step} "
                        f"optimizer_step={optimizer_step}] "
                        f"loss={loss_value:.6f} "
                        f"step={step_sec:.3f}s "
                        f"peak_vram={peak_mb} MB",
                        flush=True,
                    )

                if (
                    should_update
                    and optimizer_step % args.save_every == 0
                ):
                    with logger.measure(
                        "checkpoint",
                        "save",
                        epoch=epoch,
                        step=global_step,
                    ):
                        path = save_checkpoint(
                            output_dir=output_dir,
                            model=model,
                            optimizer=optimizer,
                            epoch=epoch,
                            step=global_step,
                            optimizer_step=optimizer_step,
                            config=config,
                        )

                    print(
                        f"Checkpoint saved: {path}",
                        flush=True,
                    )

                if (
                    args.max_steps > 0
                    and global_step >= args.max_steps
                ):
                    stop_training = True
                    break

            # Flush any remaining gradients if stopped
            # before reaching the accumulation boundary.
            if accumulation_count > 0:
                with logger.measure(
                    "training",
                    "optimizer_step_final",
                    epoch=epoch,
                    step=global_step,
                ):
                    correction = (
                        args.grad_accum / accumulation_count
                    )

                    for parameter in trainable_parameters:
                        if parameter.grad is not None:
                            parameter.grad.mul_(
                                correction
                            )

                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        max_norm=args.max_grad_norm,
                    )

                    optimizer.step()
                    optimizer.zero_grad(
                        set_to_none=True
                    )
                    optimizer_step += 1
                    accumulation_count = 0

            synchronize(device)

            logger.log(
                phase="training",
                event="epoch_total",
                duration_sec=(
                    time.perf_counter() - epoch_start
                ),
                epoch=epoch,
                step=global_step,
            )

            with logger.measure(
                "checkpoint",
                "save_epoch_end",
                epoch=epoch,
                step=global_step,
            ):
                save_checkpoint(
                    output_dir=output_dir,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch if stop_training else epoch + 1,
                    step=global_step,
                    optimizer_step=optimizer_step,
                    config=config,
                )

            if stop_training:
                break

        print(
            f"Training completed. "
            f"Logs: {log_dir.resolve()}",
            flush=True,
        )

    except Exception:
        status = "error"
        raise

    finally:
        logger.close(status=status)


if __name__ == "__main__":
    main()
