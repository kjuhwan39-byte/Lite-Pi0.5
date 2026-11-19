
import gc
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config
from prepare_droid_lerobot import DroidLeRobotDataset


CHECKPOINT_PATH = Path(
    "outputs/lite_pi05/droid_lerobot_500steps/"
    "best_validation_checkpoint.pt"
)

TOKEN_SETTINGS = (32, 64, 128)
WARMUP_RUNS = 30
MEASURE_RUNS = 30
ODE_STEPS = 10
SEED = 42


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: move_to_device(item, device)
            for key, item in value.items()
        }
    return value


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    assert CHECKPOINT_PATH.is_file(), CHECKPOINT_PATH

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    base_config = LitePi0Config(**checkpoint["config"])

    dataset = DroidLeRobotDataset(
        "val",
        "data/droid_lerobot",
        horizon=base_config.action_horizon,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))
    observation = move_to_device(
        batch["observation"], device
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    noise = torch.randn(
        (
            1,
            base_config.action_horizon,
            base_config.action_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ).to(device)

    results = {}

    for token_count in TOKEN_SETTINGS:
        print(
            f"\n=== VISUAL TOKENS {token_count} ===",
            flush=True,
        )

        config = replace(
            base_config,
            visual_tokens=token_count,
            token_strategy="uniform",
            enable_runtime_logging=False,
        )

        torch.manual_seed(SEED)

        model = LitePi0(config).to(device)

        missing, unexpected = model.load_state_dict(
            checkpoint["model"],
            strict=False,
        )

        parameters = dict(model.named_parameters())
        trainable_missing = [
            name for name in missing
            if name in parameters
            and parameters[name].requires_grad
        ]

        assert not trainable_missing, trainable_missing
        assert not unexpected, unexpected

        model.eval()

        with torch.inference_mode():
            # Warmup: exclude initial CUDA execution overhead.
            for _ in range(WARMUP_RUNS):
                model.sample_actions(
                    observation=observation,
                    noise=noise,
                    num_steps=ODE_STEPS,
                )

            synchronize(device)

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            times = []

            for run_idx in range(MEASURE_RUNS):
                synchronize(device)
                start = time.perf_counter()

                actions = model.sample_actions(
                    observation=observation,
                    noise=noise,
                    num_steps=ODE_STEPS,
                )

                synchronize(device)
                elapsed = time.perf_counter() - start
                times.append(elapsed)

                assert torch.isfinite(actions).all()

                print(
                    f"  Run {run_idx + 1:02d}/{MEASURE_RUNS} "
                    f"| {elapsed:.4f}s",
                    flush=True,
                )

        mean_time = statistics.mean(times)
        median_time = statistics.median(times)
        std_time = statistics.stdev(times)
        min_time = min(times)
        max_time = max(times)

        peak_memory = (
            torch.cuda.max_memory_allocated(device) / 1024**2
            if device.type == "cuda"
            else 0.0
        )

        results[token_count] = {
            "mean": mean_time,
            "median": median_time,
            "std": std_time,
            "min": min_time,
            "max": max_time,
            "peak": peak_memory,
        }

        print(
            f"Tokens={token_count} | "
            f"Mean={mean_time:.4f}s | "
            f"Median={median_time:.4f}s | "
            f"Std={std_time:.4f}s | "
            f"Peak={peak_memory:.2f} MiB",
            flush=True,
        )

        if hasattr(model, "close_logger"):
            model.close_logger()

        del model
        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n=== VISUAL TOKEN BENCHMARK ===")

    for token_count, result in results.items():
        print(
            f"Tokens {token_count:3d} | "
            f"Mean={result['mean']:.4f}s | "
            f"Median={result['median']:.4f}s | "
            f"Std={result['std']:.4f}s | "
            f"Min={result['min']:.4f}s | "
            f"Max={result['max']:.4f}s | "
            f"Peak={result['peak']:.2f} MiB"
        )

    print("VISUAL TOKEN BENCHMARK: PASS")


if __name__ == "__main__":
    main()
