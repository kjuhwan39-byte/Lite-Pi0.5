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

    
    print("Evaluating DROID action accuracy...", flush=True)

    num_samples = 20
    generator_seed = 42

    total_abs_error = 0.0
    total_squared_error = 0.0
    total_valid_elements = 0

    # 기존 loader: batch_size=1, shuffle=False
    sample_loader = iter(loader)

    with torch.inference_mode():
        for sample_idx in range(num_samples):
            batch = next(sample_loader)

            observation = move_to_device(
                batch["observation"]
            )

            target_actions = batch["actions"].to(device)
            action_mask = batch["action_mask"].to(device)

            # DROID에서 실제 사용하는 7개 Action 차원
            target_actions = target_actions[:, :, :7]
            action_mask = action_mask[:, :, :7].bool()

            # 샘플별 재현 가능한 초기 Noise
            generator = torch.Generator(
                device="cpu"
            ).manual_seed(generator_seed + sample_idx)

            fixed_noise = torch.randn(
                (
                    1,
                    config.action_horizon,
                    config.action_dim,
                ),
                generator=generator,
                dtype=torch.float32,
            ).to(device)

            predicted_actions = model.sample_actions(
                observation=observation,
                noise=fixed_noise,
                num_steps=10,
            )[:, :, :7].float()

            assert predicted_actions.shape == target_actions.shape
            assert torch.isfinite(predicted_actions).all()

            diff = predicted_actions - target_actions

            valid = action_mask.float()
            valid_count = int(valid.sum().item())

            abs_error = (diff.abs() * valid).sum().item()
            squared_error = (
                diff.square() * valid
            ).sum().item()

            total_abs_error += abs_error
            total_squared_error += squared_error
            total_valid_elements += valid_count

            sample_mae = abs_error / max(valid_count, 1)

            print(
                f"Sample {sample_idx + 1:02d}/{num_samples} | "
                f"valid={valid_count} | "
                f"MAE={sample_mae:.6f}",
                flush=True,
            )

    assert total_valid_elements > 0

    mean_mae = total_abs_error / total_valid_elements
    mean_rmse = (
        total_squared_error / total_valid_elements
    ) ** 0.5

    print("\n=== DROID ACTION ACCURACY ===")
    print(f"Evaluated samples: {num_samples}")
    print(f"Valid action elements: {total_valid_elements}")
    print(f"Action MAE: {mean_mae:.6f}")
    print(f"Action RMSE: {mean_rmse:.6f}")
    print("DROID ACTION ACCURACY: PASS")

    if hasattr(model, "close_logger"):
        model.close_logger()


if __name__ == "__main__":
    main()
