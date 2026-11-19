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

    
    
    
    print("Comparing ODE actions on 20 samples...", flush=True)

    ode_steps_list = [5, 10, 20]
    num_samples = 20

    # Validation 샘플 20개 사용
    # 기존 loader는 batch_size=1, shuffle=False
    sample_loader = iter(loader)

    mae_values = {5: [], 10: []}
    rmse_values = {5: [], 10: []}
    max_diff_values = {5: [], 10: []}

    for sample_idx in range(num_samples):
        batch = next(sample_loader)

        observation = move_to_device(
            batch["observation"]
        )

        # 샘플마다 고정된 초기 Noise 생성
        generator = torch.Generator(
            device="cpu"
        ).manual_seed(42 + sample_idx)

        fixed_noise = torch.randn(
            (1, config.action_horizon, config.action_dim),
            generator=generator,
            dtype=torch.float32,
        ).to(device)

        action_results = {}

        with torch.inference_mode():
            for ode_steps in ode_steps_list:
                actions = model.sample_actions(
                    observation=observation,
                    noise=fixed_noise.clone(),
                    num_steps=ode_steps,
                )

                assert tuple(actions.shape) == (
                    1,
                    config.action_horizon,
                    config.action_dim,
                )
                assert torch.isfinite(actions).all()

                # DROID 유효 Action 차원: 앞의 7개
                action_results[ode_steps] = (
                    actions[:, :, :7]
                    .float()
                    .detach()
                    .cpu()
                    .clone()
                )

        reference = action_results[20]

        for ode_steps in [5, 10]:
            diff = action_results[ode_steps] - reference

            mae_values[ode_steps].append(
                diff.abs().mean().item()
            )
            rmse_values[ode_steps].append(
                diff.square().mean().sqrt().item()
            )
            max_diff_values[ode_steps].append(
                diff.abs().max().item()
            )

        print(
            f"Sample {sample_idx + 1:02d}/{num_samples} | "
            f"ODE 5 MAE={mae_values[5][-1]:.6f} | "
            f"ODE 10 MAE={mae_values[10][-1]:.6f}",
            flush=True,
        )

    print("\n=== 20-SAMPLE ODE ACTION COMPARISON ===")

    for ode_steps in [5, 10]:
        mean_mae = sum(mae_values[ode_steps]) / num_samples
        mean_rmse = sum(rmse_values[ode_steps]) / num_samples
        worst_diff = max(max_diff_values[ode_steps])

        print(
            f"ODE {ode_steps:2d} vs 20 | "
            f"Mean MAE={mean_mae:.6f} | "
            f"Mean RMSE={mean_rmse:.6f} | "
            f"MaxDiff={worst_diff:.6f}",
            flush=True,
        )

    print("DROID 20-SAMPLE ODE COMPARISON: PASS")


    if hasattr(model, "close_logger"):
        model.close_logger()


if __name__ == "__main__":
    main()
