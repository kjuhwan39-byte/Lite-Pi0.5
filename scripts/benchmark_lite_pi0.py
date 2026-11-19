
#!/usr/bin/env python3
"""
Benchmark Lite-Pi0.5 architecture variants.

Experiments:
    text layers: 32, 24, 16
    visual tokens: 256, 128, 64

Metrics:
    - Model initialization time
    - Total / trainable parameters
    - Context token count
    - Observation encoding latency
    - Cross-attention K/V preparation latency
    - Action Expert ODE latency
    - End-to-end model inference latency
    - CUDA peak allocated / reserved memory
    - CUDA current allocated / reserved memory

Input:
    Preprocessed DROID samples compatible with
    scripts/train_lite_pi0.py.

Outputs:
    benchmark_runs.csv
    benchmark_summary.csv
    benchmark_components.csv
    benchmark_config.json

Important:
    This script benchmarks randomly initialized
    Action Expert parameters unless --checkpoint-dir
    supplies trained checkpoints for every variant.

    Latency comparisons without trained checkpoints
    remain useful for architecture analysis, but
    action quality must not be inferred from them.

    Visual token reduction currently occurs AFTER
    SmolVLM2 encoding. Therefore, reducing visual
    tokens does not reduce the cost of the VLM itself.
"""

from __future__ import annotations

import argparse
import csv
import gc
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

from train_lite_pi0 import (
    PreprocessedDroidDataset,
    collate_droid,
)


DEFAULT_LAYERS = (32, 24, 16)
DEFAULT_VISUAL_TOKENS = (256, 128, 64)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def clear_gpu_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        synchronize(device)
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

    synchronize(device)

    scale = 1024.0 ** 2

    return {
        "peak_allocated_mb": (
            torch.cuda.max_memory_allocated(device) / scale
        ),
        "peak_reserved_mb": (
            torch.cuda.max_memory_reserved(device) / scale
        ),
        "allocated_mb": (
            torch.cuda.memory_allocated(device) / scale
        ),
        "reserved_mb": (
            torch.cuda.memory_reserved(device) / scale
        ),
    }


def measure_call(
    function,
    device: torch.device,
) -> tuple[Any, float]:
    synchronize(device)
    start = time.perf_counter()

    result = function()

    synchronize(device)
    elapsed = time.perf_counter() - start

    return result, elapsed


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


def mean(values: list[float]) -> float:
    if not values:
        return float("nan")

    return float(statistics.mean(values))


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


def move_observation(
    observation: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """
    Move state to GPU.

    Camera tensors remain on CPU because the
    backbone processor converts them to PIL.
    """
    result = dict(observation)

    result["state"] = torch.as_tensor(
        observation["state"],
        device=device,
        dtype=torch.float32,
    )

    return result


def create_dataloader(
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
        collate_fn=collate_droid,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def find_checkpoint(
    checkpoint_dir: Optional[str],
    layers: int,
    visual_tokens: int,
) -> Optional[Path]:
    """
    Expected checkpoint naming:
        layers_16_tokens_64.pt
        layers_16_tokens_128.pt
        ...
    """
    if checkpoint_dir is None:
        return None

    path = (
        Path(checkpoint_dir)
        / f"layers_{layers}_tokens_{visual_tokens}.pt"
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint for variant: {path}"
        )

    return path


def load_variant_weights(
    model: LitePi0,
    checkpoint_path: Path,
) -> None:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    state = checkpoint.get(
        "model",
        checkpoint,
    )

    result = model.load_state_dict(
        state,
        strict=False,
    )

    missing = [
        key
        for key in result.missing_keys
        if not key.startswith("backbone.model.")
    ]

    if missing:
        raise RuntimeError(
            "Checkpoint is missing required parameters: "
            f"{missing[:20]}"
        )

    if result.unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint parameters: "
            f"{result.unexpected_keys[:20]}"
        )


def benchmark_one_inference(
    model: LitePi0,
    observation: Mapping[str, Any],
    device: torch.device,
    flow_steps: int,
    seed: int,
) -> dict[str, float]:
    """
    Benchmark one observation batch.

    Components:
        - VLM/context encoding
        - Cross-attention K/V preparation
        - ODE action generation

    All component durations use synchronized
    wall-clock measurements.
    """

    generator = torch.Generator(
        device=device
    )
    generator.manual_seed(seed)

    batch_size = int(
        observation["state"].shape[0]
    )

    noise = torch.randn(
        batch_size,
        model.config.action_horizon,
        model.config.action_dim,
        device=device,
        dtype=torch.float32,
        generator=generator,
    )

    reset_peak_memory(device)

    (context, context_mask), encoding_sec = measure_call(
        lambda: model.encode_observation(
            observation
        ),
        device,
    )

    prepared_context, kv_sec = measure_call(
        lambda: model.action_expert.prepare_context(
            context,
            context_mask,
        ),
        device,
    )

    def run_ode() -> Tensor:
        x_t = noise.clone()

        for step_index in range(flow_steps):
            timestep = torch.full(
                (batch_size,),
                1.0 - step_index / float(flow_steps),
                device=device,
                dtype=torch.float32,
            )

            velocity = (
                model.action_expert.predict_velocity(
                    noisy_actions=x_t,
                    timestep=timestep,
                    prepared_context=prepared_context,
                )
            )

            x_t = (
                x_t - velocity / float(flow_steps)
            )

        return x_t

    _, ode_sec = measure_call(
        run_ode,
        device,
    )

    memory = memory_snapshot(device)

    return {
        "context_tokens": float(context.shape[1]),
        "encoding_sec": encoding_sec,
        "kv_projection_sec": kv_sec,
        "ode_sec": ode_sec,
        "total_inference_sec": (
            encoding_sec + kv_sec + ode_sec
        ),
        **memory,
    }


def build_variant(
    args: argparse.Namespace,
    layers: int,
    visual_tokens: int,
    device: torch.device,
) -> tuple[LitePi0, LitePi0Config, float]:
    config = LitePi0Config(
        model_id=args.model_id,
        num_hidden_layers=layers,
        visual_tokens=visual_tokens,
        token_strategy=args.token_strategy,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        action_horizon=args.action_horizon,
        flow_steps=args.flow_steps,
        freeze_vlm=True,
        enable_runtime_logging=False,
        preserve_full_context=False,
    )

    synchronize(device)
    start = time.perf_counter()

    model = LitePi0(config=config)
    model.to(device)

    synchronize(device)
    initialization_sec = (
        time.perf_counter() - start
    )

    model.eval()

    checkpoint_path = find_checkpoint(
        args.checkpoint_dir,
        layers,
        visual_tokens,
    )

    if checkpoint_path is not None:
        load_variant_weights(
            model,
            checkpoint_path,
        )

    return model, config, initialization_sec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Lite-Pi0.5 variants."
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark/lite_pi05",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=(
            "HuggingFaceTB/"
            "SmolVLM2-500M-Video-Instruct"
        ),
    )

    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_LAYERS),
    )
    parser.add_argument(
        "--visual-tokens",
        type=int,
        nargs="+",
        default=list(DEFAULT_VISUAL_TOKENS),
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
        "--warmup-runs",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--measured-runs",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.flow_steps <= 0:
        raise ValueError(
            "flow-steps must be positive."
        )

    if args.measured_runs <= 0:
        raise ValueError(
            "measured-runs must be positive."
        )

    if args.batch_size <= 0:
        raise ValueError(
            "batch-size must be positive."
        )

    if args.warmup_runs < 0:
        raise ValueError(
            "warmup-runs cannot be negative."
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
            "benchmark_%Y%m%d_%H%M%S"
        )
    )

    output_dir = (
        Path(args.output_dir) / experiment_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    runs_csv = (
        output_dir / "benchmark_runs.csv"
    )
    summary_csv = (
        output_dir / "benchmark_summary.csv"
    )
    components_csv = (
        output_dir / "benchmark_components.csv"
    )

    config_record = {
        "experiment_id": experiment_id,
        "model_id": args.model_id,
        "layers": args.layers,
        "visual_tokens": args.visual_tokens,
        "token_strategy": args.token_strategy,
        "flow_steps": args.flow_steps,
        "batch_size": args.batch_size,
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "device": str(device),
        "checkpoint_dir": args.checkpoint_dir,
    }

    (
        output_dir / "benchmark_config.json"
    ).write_text(
        json.dumps(
            config_record,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    dataloader = create_dataloader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Reuse one representative batch for every variant.
    # This isolates architecture effects from input
    # sequence-length differences across observations.
    batch = next(iter(dataloader))

    observation = move_observation(
        batch["observation"],
        device,
    )

    run_fields = [
        "experiment_id",
        "layers",
        "visual_tokens",
        "run_index",
        "context_tokens",
        "encoding_sec",
        "kv_projection_sec",
        "ode_sec",
        "total_inference_sec",
        "peak_allocated_mb",
        "peak_reserved_mb",
        "allocated_mb",
        "reserved_mb",
    ]

    component_fields = [
        "experiment_id",
        "layers",
        "visual_tokens",
        "run_index",
        "component",
        "duration_sec",
    ]

    summary_fields = [
        "experiment_id",
        "layers",
        "visual_tokens",
        "flow_steps",
        "initialization_sec",
        "total_parameters",
        "trainable_parameters",
        "context_tokens_mean",
        "latency_mean_sec",
        "latency_p50_sec",
        "latency_p95_sec",
        "encoding_mean_sec",
        "kv_projection_mean_sec",
        "ode_mean_sec",
        "peak_allocated_mb_mean",
        "peak_allocated_mb_max",
        "peak_reserved_mb_mean",
        "peak_reserved_mb_max",
    ]

    total_start = time.perf_counter()

    for layers in args.layers:
        if layers not in (16, 24, 32):
            raise ValueError(
                f"Unsupported layer count: {layers}"
            )

        for visual_tokens in args.visual_tokens:
            if visual_tokens <= 0:
                raise ValueError(
                    "Visual token count must be positive."
                )

            print(
                f"\nBenchmarking layers={layers}, "
                f"visual_tokens={visual_tokens}",
                flush=True,
            )

            clear_gpu_memory()

            model = None

            try:
                (
                    model,
                    model_config,
                    initialization_sec,
                ) = build_variant(
                    args=args,
                    layers=layers,
                    visual_tokens=visual_tokens,
                    device=device,
                )

                parameters = model.parameter_report()

                with torch.inference_mode():
                    for warmup_index in range(
                        args.warmup_runs
                    ):
                        benchmark_one_inference(
                            model=model,
                            observation=observation,
                            device=device,
                            flow_steps=args.flow_steps,
                            seed=(
                                args.seed + warmup_index
                            ),
                        )

                    results: list[dict[str, float]] = []

                    for run_index in range(
                        args.measured_runs
                    ):
                        result = benchmark_one_inference(
                            model=model,
                            observation=observation,
                            device=device,
                            flow_steps=args.flow_steps,
                            seed=(
                                args.seed + 1000 + run_index
                            ),
                        )

                        results.append(result)

                        row = {
                            "experiment_id": experiment_id,
                            "layers": layers,
                            "visual_tokens": visual_tokens,
                            "run_index": run_index,
                            **result,
                        }

                        append_csv(
                            runs_csv,
                            row,
                            run_fields,
                        )

                        components = {
                            "vlm_context_encoding": (
                                result["encoding_sec"]
                            ),
                            "cross_attention_kv": (
                                result["kv_projection_sec"]
                            ),
                            "action_expert_ode": (
                                result["ode_sec"]
                            ),
                            "total_inference": (
                                result["total_inference_sec"]
                            ),
                        }

                        for component, duration in (
                            components.items()
                        ):
                            append_csv(
                                components_csv,
                                {
                                    "experiment_id": (
                                        experiment_id
                                    ),
                                    "layers": layers,
                                    "visual_tokens": (
                                        visual_tokens
                                    ),
                                    "run_index": run_index,
                                    "component": component,
                                    "duration_sec": duration,
                                },
                                component_fields,
                            )

                        print(
                            f"  run {run_index + 1}/"
                            f"{args.measured_runs}: "
                            f"latency="
                            f"{result['total_inference_sec']:.3f}s, "
                            f"peak="
                            f"{result['peak_allocated_mb']:.1f}MB",
                            flush=True,
                        )

                latencies = [
                    result["total_inference_sec"]
                    for result in results
                ]

                allocated_peaks = [
                    result["peak_allocated_mb"]
                    for result in results
                ]

                reserved_peaks = [
                    result["peak_reserved_mb"]
                    for result in results
                ]

                summary = {
                    "experiment_id": experiment_id,
                    "layers": layers,
                    "visual_tokens": visual_tokens,
                    "flow_steps": args.flow_steps,
                    "initialization_sec": initialization_sec,
                    "total_parameters": parameters[
                        "total_parameters"
                    ],
                    "trainable_parameters": parameters[
                        "trainable_parameters"
                    ],
                    "context_tokens_mean": mean(
                        [
                            result["context_tokens"]
                            for result in results
                        ]
                    ),
                    "latency_mean_sec": mean(latencies),
                    "latency_p50_sec": percentile(
                        latencies, 50
                    ),
                    "latency_p95_sec": percentile(
                        latencies, 95
                    ),
                    "encoding_mean_sec": mean(
                        [
                            result["encoding_sec"]
                            for result in results
                        ]
                    ),
                    "kv_projection_mean_sec": mean(
                        [
                            result["kv_projection_sec"]
                            for result in results
                        ]
                    ),
                    "ode_mean_sec": mean(
                        [
                            result["ode_sec"]
                            for result in results
                        ]
                    ),
                    "peak_allocated_mb_mean": mean(
                        allocated_peaks
                    ),
                    "peak_allocated_mb_max": max(
                        allocated_peaks
                    ),
                    "peak_reserved_mb_mean": mean(
                        reserved_peaks
                    ),
                    "peak_reserved_mb_max": max(
                        reserved_peaks
                    ),
                }

                append_csv(
                    summary_csv,
                    summary,
                    summary_fields,
                )

                print(
                    f"Completed: layers={layers}, "
                    f"tokens={visual_tokens}, "
                    f"mean_latency="
                    f"{summary['latency_mean_sec']:.3f}s",
                    flush=True,
                )

            finally:
                if model is not None:
                    del model

                clear_gpu_memory()

    synchronize(device)

    total_duration = (
        time.perf_counter() - total_start
    )

    print(
        f"\nAll benchmarks completed in "
        f"{total_duration:.2f}s"
    )

    print(
        f"Results saved to: {output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
