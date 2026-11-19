import gc
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config
from prepare_droid_lerobot import DroidLeRobotDataset


CHECKPOINT = Path(
    "outputs/lite_pi05/droid_lerobot_500steps/"
    "best_validation_checkpoint.pt"
)

NUM_SAMPLES = 20
ODE_STEPS = 10
SEED = 42


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {
            k: to_device(v, device)
            for k, v in value.items()
        }
    return value


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(splitting, checkpoint, config, dataset, device):
    print(
        f"\n=== IMAGE SPLITTING {splitting} ===",
        flush=True,
    )

    model = LitePi0(config).to(device)

    missing, unexpected = model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )

    params = dict(model.named_parameters())
    trainable_missing = [
        name for name in missing
        if name in params and params[name].requires_grad
    ]

    if trainable_missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: "
            f"{trainable_missing}, {unexpected}"
        )

    model.eval()
    model.backbone.processor.image_processor.do_image_splitting = splitting

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    abs_error_sum = 0.0
    squared_error_sum = 0.0
    valid_count = 0
    inference_times = []

    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for i, batch in enumerate(loader):
            if i >= NUM_SAMPLES:
                break

            observation = to_device(
                batch["observation"], device
            )
            target = batch["actions"].to(device)
            mask = batch["action_mask"].to(device).bool()

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(SEED + i)

            noise = torch.randn(
                (
                    1,
                    config.action_horizon,
                    config.action_dim,
                ),
                generator=generator,
                dtype=torch.float32,
            ).to(device)

            sync(device)
            start = time.perf_counter()

            predicted = model.sample_actions(
                observation=observation,
                noise=noise,
                num_steps=ODE_STEPS,
            )

            sync(device)
            elapsed = time.perf_counter() - start
            inference_times.append(elapsed)

            if not torch.isfinite(predicted).all():
                raise RuntimeError(
                    f"Non-finite action at sample {i}"
                )

            # DROID has 7 meaningful action dimensions.
            predicted = predicted[..., :7]
            target = target[..., :7]
            mask = mask[..., :7]

            difference = predicted.float() - target.float()

            abs_error_sum += (
                difference.abs() * mask
            ).sum().item()

            squared_error_sum += (
                difference.square() * mask
            ).sum().item()

            valid_count += mask.sum().item()

            print(
                f"Sample {i + 1:02d}/{NUM_SAMPLES} "
                f"| Time={elapsed:.4f}s",
                flush=True,
            )

    if valid_count == 0:
        raise RuntimeError("No valid action elements")

    mae = abs_error_sum / valid_count
    rmse = math.sqrt(squared_error_sum / valid_count)

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )

    result = {
        "mae": mae,
        "rmse": rmse,
        "time": statistics.mean(inference_times),
        "memory": peak_memory,
        "valid": valid_count,
    }

    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Mean inference time: {result['time']:.4f}s")
    print(f"Peak GPU memory: {peak_memory:.2f} MiB")
    print(f"Valid elements: {valid_count}")

    model.close_logger()
    del model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    config = replace(
        LitePi0Config(**checkpoint["config"]),
        visual_tokens=64,
        token_strategy="uniform",
        enable_runtime_logging=False,
    )

    dataset = DroidLeRobotDataset(
        "val",
        "data/droid_lerobot",
        horizon=config.action_horizon,
    )

    results = {}

    for splitting in [True, False]:
        results[splitting] = evaluate(
            splitting,
            checkpoint,
            config,
            dataset,
            device,
        )

    on = results[True]
    off = results[False]

    print("\n=== FINAL COMPARISON ===")
    print(
        f"MAE: ON={on['mae']:.6f}, "
        f"OFF={off['mae']:.6f}"
    )
    print(
        f"RMSE: ON={on['rmse']:.6f}, "
        f"OFF={off['rmse']:.6f}"
    )
    print(
        f"Time: ON={on['time']:.4f}s, "
        f"OFF={off['time']:.4f}s"
    )
    print(
        f"Memory: ON={on['memory']:.2f} MiB, "
        f"OFF={off['memory']:.2f} MiB"
    )

    print(
        "MAE change: "
        f"{(off['mae'] / on['mae'] - 1) * 100:+.2f}%"
    )
    print(
        "RMSE change: "
        f"{(off['rmse'] / on['rmse'] - 1) * 100:+.2f}%"
    )
    print(
        "Time reduction: "
        f"{(1 - off['time'] / on['time']) * 100:.2f}%"
    )

    print("\nIMAGE SPLITTING COMPARISON: PASS")


if __name__ == "__main__":
    main()
