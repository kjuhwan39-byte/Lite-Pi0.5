import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config
from prepare_droid_lerobot import DroidLeRobotDataset


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = Path(
        "outputs/lite_pi05/droid_lerobot_500steps/"
        "best_validation_checkpoint.pt"
    )

    print("Loading checkpoint:", checkpoint_path, flush=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = LitePi0Config(**checkpoint["config"])

    model = LitePi0(config).to(device)

    missing, unexpected = model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )

    parameters = dict(model.named_parameters())

    trainable_missing = [
        name for name in missing
        if name in parameters and parameters[name].requires_grad
    ]

    assert not trainable_missing, trainable_missing
    assert not unexpected, unexpected

    print("Checkpoint loaded successfully.", flush=True)

    dataset = DroidLeRobotDataset(
        "val",
        "data/droid_lerobot",
        horizon=config.action_horizon,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))
    observation = batch["observation"]

    def move_to_device(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {
                k: move_to_device(v)
                for k, v in value.items()
            }
        return value

    observation = move_to_device(observation)

    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    
    print("Running ODE inference benchmark...", flush=True)

    warmup_runs = 3
    measure_runs = 10
    ode_steps_list = [5, 10, 20]

    # 모든 조건에서 동일한 초기 noise 사용
    generator = torch.Generator(device="cpu").manual_seed(42)
    fixed_noise = torch.randn(
        (1, config.action_horizon, config.action_dim),
        generator=generator,
        dtype=torch.float32,
    ).to(device)

    results = []

    for ode_steps in ode_steps_list:
        print(
            f"\n=== ODE Steps: {ode_steps} ===",
            flush=True,
        )

        timings = []

        # GPU 메모리 피크는 조건별로 초기화
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        # 워밍업
        with torch.inference_mode():
            for _ in range(warmup_runs):
                actions = model.sample_actions(
                    observation=observation,
                    noise=fixed_noise,
                    num_steps=ode_steps,
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # 실제 측정
        for run in range(measure_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            with torch.inference_mode():
                actions = model.sample_actions(
                    observation=observation,
                    noise=fixed_noise,
                    num_steps=ode_steps,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start
            timings.append(elapsed)

            assert tuple(actions.shape) == (
                1,
                config.action_horizon,
                config.action_dim,
            )
            assert torch.isfinite(actions).all()

            print(
                f"Run {run + 1:02d}: {elapsed:.4f}s",
                flush=True,
            )

        mean_time = sum(timings) / len(timings)

        peak_mb = (
            torch.cuda.max_memory_allocated() / 1024**2
            if device.type == "cuda"
            else 0.0
        )

        results.append(
            {
                "steps": ode_steps,
                "mean": mean_time,
                "min": min(timings),
                "max": max(timings),
                "peak_mb": peak_mb,
            }
        )

    print("\n=== INFERENCE BENCHMARK SUMMARY ===")
    print(
        f"{'ODE Steps':>10} "
        f"{'Mean(s)':>10} "
        f"{'Min(s)':>10} "
        f"{'Max(s)':>10} "
        f"{'Peak MiB':>12}"
    )

    for result in results:
        print(
            f"{result['steps']:>10} "
            f"{result['mean']:>10.4f} "
            f"{result['min']:>10.4f} "
            f"{result['max']:>10.4f} "
            f"{result['peak_mb']:>12.2f}"
        )

    print("DROID INFERENCE BENCHMARK: PASS")



    if hasattr(model, "close_logger"):
        model.close_logger()


if __name__ == "__main__":
    main()
