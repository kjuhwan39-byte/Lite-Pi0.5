
import gc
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

VISUAL_TOKEN_SETTINGS = (32, 64, 128)
NUM_SAMPLES = 1945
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


def evaluate(model, config, loader, device):
    total_abs = 0.0
    total_squared = 0.0
    total_valid = 0
    total_time = 0.0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.inference_mode():
        for sample_idx, batch in enumerate(loader):
            if sample_idx >= NUM_SAMPLES:
                break

            observation = move_to_device(
                batch["observation"], device
            )

            target = batch["actions"][:, :, :7].to(device)
            mask = batch["action_mask"][:, :, :7].to(
                device
            ).bool()

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(SEED + sample_idx)

            noise = torch.randn(
                (
                    1,
                    config.action_horizon,
                    config.action_dim,
                ),
                generator=generator,
                dtype=torch.float32,
            ).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            prediction = model.sample_actions(
                observation=observation,
                noise=noise,
                num_steps=ODE_STEPS,
            )[:, :, :7].float()

            if device.type == "cuda":
                torch.cuda.synchronize()

            total_time += time.perf_counter() - start

            assert prediction.shape == target.shape
            assert torch.isfinite(prediction).all()

            diff = prediction - target
            valid = mask.float()

            total_abs += (diff.abs() * valid).sum().item()
            total_squared += (
                diff.square() * valid
            ).sum().item()
            total_valid += int(valid.sum().item())

            print(
                f"  Sample {sample_idx + 1:02d}/{NUM_SAMPLES}",
                flush=True,
            )

    assert total_valid > 0

    mae = total_abs / total_valid
    rmse = (total_squared / total_valid) ** 0.5
    mean_time = total_time / NUM_SAMPLES

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )

    return mae, rmse, mean_time, peak_memory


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

    results = {}

    for token_count in VISUAL_TOKEN_SETTINGS:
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

        mae, rmse, mean_time, peak_memory = evaluate(
            model, config, loader, device
        )

        results[token_count] = (
            mae, rmse, mean_time, peak_memory
        )

        print(
            f"Tokens={token_count} | "
            f"MAE={mae:.6f} | "
            f"RMSE={rmse:.6f} | "
            f"Time={mean_time:.4f}s | "
            f"Peak GPU={peak_memory:.2f} MiB",
            flush=True,
        )

        if hasattr(model, "close_logger"):
            model.close_logger()

        del model
        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\n=== VISUAL TOKEN COMPARISON ===")

    for token_count, values in results.items():
        mae, rmse, mean_time, peak_memory = values

        print(
            f"Tokens {token_count:3d} | "
            f"MAE={mae:.6f} | "
            f"RMSE={rmse:.6f} | "
            f"Time={mean_time:.4f}s | "
            f"Peak={peak_memory:.2f} MiB"
        )

    print("VISUAL TOKEN COMPARISON: PASS")


if __name__ == "__main__":
    main()
