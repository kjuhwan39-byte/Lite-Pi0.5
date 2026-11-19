
#!/usr/bin/env python3
"""
Offline evaluation for Lite-Pi0.5.

Evaluates:
    1. Flow-matching loss
    2. Action MSE
    3. Action MAE
    4. Action RMSE
    5. Observation-to-action latency
    6. VLM/context encoding latency
    7. Action Expert ODE latency
    8. GPU peak allocated memory
    9. GPU peak reserved memory

Input:
    Preprocessed DROID .pt samples with the same schema
    used by scripts/train_lite_pi0.py.

Outputs:
    evaluation_samples.csv
    evaluation_summary.csv
    evaluation_components.csv
    evaluation_config.json

Important:
    Offline action prediction is NOT equivalent to
    robot manipulation success rate.

    Success rate requires environment rollouts or
    real robot trials.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)
from openpi.models_pytorch.runtime_logger import RuntimeLogger

from train_lite_pi0 import (
    PreprocessedDroidDataset,
    collate_droid,
)


def sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        sync_cuda(device)
        torch.cuda.reset_peak_memory_stats(device)


def memory_snapshot(
    device: torch.device,
) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
        }

    sync_cuda(device)

    divisor = 1024.0 ** 2

    return {
        "peak_allocated_mb": (
            torch.cuda.max_memory_allocated(device)
            / divisor
        ),
        "peak_reserved_mb": (
            torch.cuda.max_memory_reserved(device)
            / divisor
        ),
        "allocated_mb": (
            torch.cuda.memory_allocated(device)
            / divisor
        ),
        "reserved_mb": (
            torch.cuda.memory_reserved(device)
            / divisor
        ),
    }


def append_csv(
    path: Path,
    row: dict[str, Any],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    exists = path.exists() and path.stat().st_size > 0

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def percentile(
    values: list[float],
    q: float,
) -> float:
    if not values:
        return float("nan")

    return float(
        np.percentile(
            np.asarray(values, dtype=np.float64),
            q,
        )
    )


def mean_or_nan(values: list[float]) -> float:
    if not values:
        return float("nan")

    return float(statistics.mean(values))


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[LitePi0, LitePi0Config]:
    """
    Reconstruct LitePi0 from the training checkpoint.

    Frozen SmolVLM2 parameters are loaded from the
    original Hugging Face checkpoint.

    The training checkpoint restores trainable weights.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, Mapping):
        raise TypeError(
            "Checkpoint must be a dictionary."
        )

    if "config" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'config'."
        )

    if "model" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model'."
        )

    config = LitePi0Config(
        **checkpoint["config"]
    )

    # Avoid duplicate logging from model internals.
    config.enable_runtime_logging = False

    model = LitePi0(config=config)
    model.to(device)

    result = model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )

    # Training checkpoints intentionally omit the
    # frozen pretrained VLM weights.
    missing = [
        key
        for key in result.missing_keys
        if not key.startswith("backbone.model.")
    ]

    if missing:
        raise RuntimeError(
            "Missing model weights in checkpoint: "
            f"{missing[:20]}"
        )

    if result.unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint keys: "
            f"{result.unexpected_keys[:20]}"
        )

    model.eval()

    return model, config


def move_observation(
    observation: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """
    Move robot state to device.

    Images remain on CPU because SmolVLM2Backbone
    converts them into PIL images internally.
    """

    result = dict(observation)

    result["state"] = torch.as_tensor(
        observation["state"],
        dtype=torch.float32,
        device=device,
    )

    return result


def make_dataloader(
    data_dir: str,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    dataset = PreprocessedDroidDataset(data_dir)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_droid,
        drop_last=False,
    )


def measure_call(
    function,
    device: torch.device,
) -> tuple[Any, float]:
    """
    Measure synchronized wall-clock duration.

    Synchronization is required because CUDA kernels
    execute asynchronously.
    """

    sync_cuda(device)
    start = time.perf_counter()

    result = function()

    sync_cuda(device)
    elapsed = time.perf_counter() - start

    return result, elapsed


def compute_action_errors(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
) -> dict[str, float]:
    """
    Calculate action prediction errors over valid
    elements only.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target shapes differ."
        )

    if mask.shape != target.shape:
        raise ValueError(
            "Action mask shape does not match target."
        )

    valid = mask.bool()

    if not bool(valid.any().item()):
        return {
            "action_mse": float("nan"),
            "action_mae": float("nan"),
            "action_rmse": float("nan"),
        }

    errors = prediction.float() - target.float()

    squared = errors.square()[valid]
    absolute = errors.abs()[valid]

    mse = squared.mean().item()
    mae = absolute.mean().item()

    return {
        "action_mse": float(mse),
        "action_mae": float(mae),
        "action_rmse": float(math.sqrt(mse)),
    }


def evaluate_one_batch(
    model: LitePi0,
    batch: Mapping[str, Any],
    device: torch.device,
    flow_steps: int,
    deterministic_seed: int,
) -> dict[str, Any]:
    """
    Evaluate one batch.

    Uses:
        - fixed flow-matching noise and timestep
        - fixed initial ODE noise
        - synchronized component latency measurements

    The fixed noise makes comparisons reproducible
    for the same batch and model.
    """

    observation = move_observation(
        batch["observation"],
        device,
    )

    actions = batch["actions"].to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )

    action_mask = batch["action_mask"].to(
        device=device,
        dtype=torch.bool,
        non_blocking=True,
    )

    batch_size = actions.shape[0]

    generator = torch.Generator(
        device=device
    )
    generator.manual_seed(deterministic_seed)

    flow_noise = torch.randn(
        actions.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    flow_timestep = torch.rand(
        batch_size,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    ode_noise = torch.randn(
        actions.shape,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    reset_peak_memory(device)

    # -----------------------------------------------------
    # 1. Encode observation.
    # -----------------------------------------------------

    (context, context_mask), encoding_sec = measure_call(
        lambda: model.encode_observation(
            observation
        ),
        device,
    )

    # -----------------------------------------------------
    # 2. Flow-matching evaluation.
    # -----------------------------------------------------

    expert_output, flow_loss_sec = measure_call(
        lambda: model.action_expert(
            actions=actions,
            context=context,
            context_mask=context_mask,
            noise=flow_noise,
            timestep=flow_timestep,
        ),
        device,
    )

    if expert_output.loss is None:
        raise RuntimeError(
            "Action Expert did not return flow loss."
        )

    valid = action_mask.to(
        dtype=expert_output.loss.dtype
    )

    flow_loss = (
        (expert_output.loss * valid).sum()
        / valid.sum().clamp(min=1.0)
    ).item()

    # -----------------------------------------------------
    # 3. Prepare cross-attention context once.
    # -----------------------------------------------------

    prepared_context, kv_sec = measure_call(
        lambda: model.action_expert.prepare_context(
            context,
            context_mask,
        ),
        device,
    )

    # -----------------------------------------------------
    # 4. Run ODE manually to measure each flow step.
    # -----------------------------------------------------

    x_t = ode_noise.clone()

    flow_step_times: list[float] = []

    ode_start = time.perf_counter()

    for step_index in range(flow_steps):
        t_value = (
            1.0 - step_index / float(flow_steps)
        )

        timestep = torch.full(
            (batch_size,),
            t_value,
            device=device,
            dtype=torch.float32,
        )

        velocity, step_sec = measure_call(
            lambda: model.action_expert.predict_velocity(
                noisy_actions=x_t,
                timestep=timestep,
                prepared_context=prepared_context,
            ),
            device,
        )

        x_t = (
            x_t
            - velocity / float(flow_steps)
        )

        flow_step_times.append(step_sec)

    sync_cuda(device)
    ode_sec = time.perf_counter() - ode_start

    prediction = x_t

    # -----------------------------------------------------
    # 5. Compute action errors.
    # -----------------------------------------------------

    errors = compute_action_errors(
        prediction=prediction,
        target=actions,
        mask=action_mask,
    )

    memory = memory_snapshot(device)

    return {
        "batch_size": batch_size,
        "flow_loss": float(flow_loss),
        "context_tokens": int(context.shape[1]),
        "encoding_sec": encoding_sec,
        "flow_loss_sec": flow_loss_sec,
        "kv_projection_sec": kv_sec,
        "ode_sec": ode_sec,
        "ode_step_mean_sec": mean_or_nan(
            flow_step_times
        ),
        "ode_step_max_sec": (
            max(flow_step_times)
            if flow_step_times
            else float("nan")
        ),
        "observation_to_action_sec": (
            encoding_sec + kv_sec + ode_sec
        ),
        "peak_allocated_mb": memory[
            "peak_allocated_mb"
        ],
        "peak_reserved_mb": memory[
            "peak_reserved_mb"
        ],
        **errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Lite-Pi0.5 offline."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation/lite_pi05",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--flow-steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="0 evaluates the entire dataset.",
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
        raise ValueError(
            "batch-size must be positive."
        )

    if args.flow_steps <= 0:
        raise ValueError(
            "flow-steps must be positive."
        )

    if args.warmup_batches < 0:
        raise ValueError(
            "warmup-batches cannot be negative."
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    experiment_id = (
        args.experiment_id
        or datetime.now().strftime(
            "eval_%Y%m%d_%H%M%S"
        )
    )

    output_dir = (
        Path(args.output_dir) / experiment_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    samples_csv = (
        output_dir / "evaluation_samples.csv"
    )
    summary_csv = (
        output_dir / "evaluation_summary.csv"
    )
    components_csv = (
        output_dir / "evaluation_components.csv"
    )

    logger = RuntimeLogger(
        log_dir=output_dir,
        filename="runtime_log.csv",
        experiment_id=experiment_id,
        device=device,
        flow_steps=args.flow_steps,
    )

    status = "ok"
    total_start = time.perf_counter()

    try:
        with logger.measure(
            "setup",
            "model_loading",
        ):
            model, config = load_model(
                args.checkpoint,
                device,
            )

        with logger.measure(
            "setup",
            "dataset_loading",
        ):
            dataloader = make_dataloader(
                data_dir=args.data_dir,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

        configuration = {
            "experiment_id": experiment_id,
            "checkpoint": args.checkpoint,
            "data_dir": args.data_dir,
            "device": str(device),
            "flow_steps": args.flow_steps,
            "batch_size": args.batch_size,
            "warmup_batches": args.warmup_batches,
            "model": asdict(config),
        }

        (
            output_dir / "evaluation_config.json"
        ).write_text(
            json.dumps(
                configuration,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        sample_fields = [
            "experiment_id",
            "batch_index",
            "batch_size",
            "layers",
            "visual_tokens",
            "flow_steps",
            "context_tokens",
            "flow_loss",
            "action_mse",
            "action_mae",
            "action_rmse",
            "encoding_sec",
            "flow_loss_sec",
            "kv_projection_sec",
            "ode_sec",
            "ode_step_mean_sec",
            "ode_step_max_sec",
            "observation_to_action_sec",
            "peak_allocated_mb",
            "peak_reserved_mb",
        ]

        component_fields = [
            "experiment_id",
            "batch_index",
            "component",
            "duration_sec",
        ]

        records: list[dict[str, Any]] = []

        model.eval()

        with torch.inference_mode():
            iterator = iter(dataloader)

            # Warmup is excluded from reported metrics.
            # If dataset is shorter than warmup, no
            # evaluation batches will remain.
            for warmup_index in range(
                args.warmup_batches
            ):
                try:
                    batch = next(iterator)
                except StopIteration:
                    break

                with logger.measure(
                    "warmup",
                    "evaluation_batch",
                    step=warmup_index,
                ):
                    evaluate_one_batch(
                        model=model,
                        batch=batch,
                        device=device,
                        flow_steps=args.flow_steps,
                        deterministic_seed=(
                            args.seed + warmup_index
                        ),
                    )

            for batch_index, batch in enumerate(
                iterator
            ):
                if (
                    args.max_batches > 0
                    and batch_index >= args.max_batches
                ):
                    break

                with logger.measure(
                    "evaluation",
                    "evaluation_batch",
                    step=batch_index,
                ):
                    result = evaluate_one_batch(
                        model=model,
                        batch=batch,
                        device=device,
                        flow_steps=args.flow_steps,
                        deterministic_seed=(
                            args.seed + 10000 + batch_index
                        ),
                    )

                record = {
                    "experiment_id": experiment_id,
                    "batch_index": batch_index,
                    "layers": config.num_hidden_layers,
                    "visual_tokens": config.visual_tokens,
                    "flow_steps": args.flow_steps,
                    **result,
                }

                append_csv(
                    samples_csv,
                    record,
                    sample_fields,
                )

                records.append(record)

                component_times = {
                    "vlm_context_encoding": (
                        result["encoding_sec"]
                    ),
                    "flow_loss_forward": (
                        result["flow_loss_sec"]
                    ),
                    "cross_attention_kv": (
                        result["kv_projection_sec"]
                    ),
                    "ode_total": result["ode_sec"],
                    "ode_step_mean": (
                        result["ode_step_mean_sec"]
                    ),
                    "observation_to_action": (
                        result["observation_to_action_sec"]
                    ),
                }

                for component, duration in (
                    component_times.items()
                ):
                    append_csv(
                        components_csv,
                        {
                            "experiment_id": experiment_id,
                            "batch_index": batch_index,
                            "component": component,
                            "duration_sec": duration,
                        },
                        component_fields,
                    )

                print(
                    f"[{batch_index + 1}] "
                    f"flow_loss={result['flow_loss']:.6f} "
                    f"mse={result['action_mse']:.6f} "
                    f"latency="
                    f"{result['observation_to_action_sec']:.3f}s "
                    f"vram="
                    f"{result['peak_allocated_mb']:.1f}MB",
                    flush=True,
                )

        if not records:
            raise RuntimeError(
                "No evaluation batches were processed. "
                "Reduce --warmup-batches or check the dataset."
            )

        metrics = [
            "flow_loss",
            "action_mse",
            "action_mae",
            "action_rmse",
            "context_tokens",
            "encoding_sec",
            "flow_loss_sec",
            "kv_projection_sec",
            "ode_sec",
            "ode_step_mean_sec",
            "observation_to_action_sec",
            "peak_allocated_mb",
            "peak_reserved_mb",
        ]

        summary = {
            "experiment_id": experiment_id,
            "layers": config.num_hidden_layers,
            "visual_tokens": config.visual_tokens,
            "flow_steps": args.flow_steps,
            "batch_size": args.batch_size,
            "num_batches": len(records),
            "num_samples": sum(
                record["batch_size"]
                for record in records
            ),
        }

        for metric in metrics:
            values = [
                float(record[metric])
                for record in records
                if math.isfinite(
                    float(record[metric])
                )
            ]

            summary[f"{metric}_mean"] = (
                mean_or_nan(values)
            )

            summary[f"{metric}_p50"] = (
                percentile(values, 50)
            )

            summary[f"{metric}_p95"] = (
                percentile(values, 95)
            )

        summary["evaluation_total_sec"] = (
            time.perf_counter() - total_start
        )

        append_csv(
            summary_csv,
            summary,
            list(summary.keys()),
        )

        print("\nEvaluation summary")
        print(
            json.dumps(
                summary,
                indent=2,
                ensure_ascii=False,
            )
        )

        print(
            f"\nResults saved to: {output_dir.resolve()}"
        )

    except Exception:
        status = "error"
        raise

    finally:
        logger.close(status=status)


if __name__ == "__main__":
    main()
