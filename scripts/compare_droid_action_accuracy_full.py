
import gc
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config
from prepare_droid_lerobot import DroidLeRobotDataset


NUM_SAMPLES = 1945
SEED = 42
ODE_STEPS = 10

CHECKPOINTS = {
    100: Path(
        "outputs/lite_pi05/droid_lerobot_100steps/"
        "checkpoint_step_00000100.pt"
    ),
    400: Path(
        "outputs/lite_pi05/droid_lerobot_500steps/"
        "best_validation_checkpoint.pt"
    ),
}


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {
            key: move_to_device(item, device)
            for key, item in value.items()
        }
    return value


def evaluate_checkpoint(path, loader, device):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    config = LitePi0Config(**checkpoint["config"])

    torch.manual_seed(SEED)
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

    del checkpoint
    model.eval()

    total_abs_error = 0.0
    total_squared_error = 0.0
    total_valid_elements = 0

    with torch.inference_mode():
        for sample_idx, batch in enumerate(loader):
            if sample_idx >= NUM_SAMPLES:
                break

            observation = move_to_device(
                batch["observation"], device
            )

            target = batch["actions"][:, :, :7].to(device)
            mask = (
                batch["action_mask"][:, :, :7]
                .to(device)
                .bool()
            )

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

            prediction = model.sample_actions(
                observation=observation,
                noise=noise,
                num_steps=ODE_STEPS,
            )[:, :, :7].float()

            assert prediction.shape == target.shape
            assert torch.isfinite(prediction).all()

            diff = prediction - target
            valid = mask.float()

            total_abs_error += (
                diff.abs() * valid
            ).sum().item()

            total_squared_error += (
                diff.square() * valid
            ).sum().item()

            total_valid_elements += int(valid.sum().item())

            print(
                f"Sample {sample_idx + 1:02d}/{NUM_SAMPLES}",
                flush=True,
            )

    assert total_valid_elements > 0

    mae = total_abs_error / total_valid_elements
    rmse = (
        total_squared_error / total_valid_elements
    ) ** 0.5

    if hasattr(model, "close_logger"):
        model.close_logger()

    del model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return mae, rmse, total_valid_elements


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    for path in CHECKPOINTS.values():
        assert path.is_file(), f"Missing checkpoint: {path}"

    dataset = DroidLeRobotDataset(
        "val",
        "data/droid_lerobot",
        horizon=50,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    results = {}

    for step, path in CHECKPOINTS.items():
        print(f"\n=== STEP {step} ===", flush=True)

        mae, rmse, count = evaluate_checkpoint(
            path, loader, device
        )

        results[step] = (mae, rmse)

        print(
            f"Step {step} | "
            f"MAE={mae:.6f} | "
            f"RMSE={rmse:.6f} | "
            f"valid={count}",
            flush=True,
        )

    mae_100, rmse_100 = results[100]
    mae_400, rmse_400 = results[400]

    mae_improvement = (
        (mae_100 - mae_400) / mae_100 * 100
    )

    rmse_improvement = (
        (rmse_100 - rmse_400) / rmse_100 * 100
    )

    print("\n=== DROID ACTION ACCURACY COMPARISON ===")
    print(f"Step 100 MAE: {mae_100:.6f}")
    print(f"Step 400 MAE: {mae_400:.6f}")
    print(f"MAE improvement: {mae_improvement:+.2f}%")
    print(f"Step 100 RMSE: {rmse_100:.6f}")
    print(f"Step 400 RMSE: {rmse_400:.6f}")
    print(f"RMSE improvement: {rmse_improvement:+.2f}%")
    print("DROID ACTION ACCURACY COMPARISON: PASS")


if __name__ == "__main__":
    main()
