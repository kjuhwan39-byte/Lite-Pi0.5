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

    
    
    print("Comparing ODE action outputs...", flush=True)

    ode_steps_list = [5, 10, 20]

    # 모든 ODE 설정에서 동일한 초기 Noise 사용
    generator = torch.Generator(device="cpu").manual_seed(42)

    fixed_noise = torch.randn(
        (1, config.action_horizon, config.action_dim),
        generator=generator,
        dtype=torch.float32,
    ).to(device)

    action_results = {}

    # 각 ODE 설정으로 Action Chunk 생성
    with torch.inference_mode():
        for ode_steps in ode_steps_list:
            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            actions = model.sample_actions(
                observation=observation,
                noise=fixed_noise.clone(),
                num_steps=ode_steps,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            assert tuple(actions.shape) == (
                1,
                config.action_horizon,
                config.action_dim,
            )
            assert torch.isfinite(actions).all()

            # DROID에서 실제 사용하는 앞의 7개 Action 차원
            valid_actions = actions[:, :, :7].float()

            action_results[ode_steps] = (
                valid_actions.detach().cpu().clone()
            )

            print(
                f"ODE {ode_steps:2d} | "
                f"time={elapsed:.4f}s | "
                f"mean={valid_actions.mean().item():.6f} | "
                f"std={valid_actions.std().item():.6f} | "
                f"min={valid_actions.min().item():.6f} | "
                f"max={valid_actions.max().item():.6f}",
                flush=True,
            )

    # ODE 20 Steps를 수치적 비교 기준으로 사용
    reference = action_results[20]

    print("\n=== ACTION DIFFERENCE VS ODE 20 ===")

    for ode_steps in [5, 10]:
        predicted = action_results[ode_steps]

        diff = predicted - reference

        mae = diff.abs().mean().item()
        rmse = diff.square().mean().sqrt().item()
        max_diff = diff.abs().max().item()

        print(
            f"ODE {ode_steps:2d} vs 20 | "
            f"MAE={mae:.6f} | "
            f"RMSE={rmse:.6f} | "
            f"MaxDiff={max_diff:.6f}",
            flush=True,
        )

    print("\n=== FIRST ACTION (7D) ===")

    for ode_steps in ode_steps_list:
        first_action = action_results[ode_steps][0, 0]

        values = [
            round(float(value), 5)
            for value in first_action
        ]

        print(
            f"ODE {ode_steps:2d}: {values}",
            flush=True,
        )

    print("\nDROID ODE ACTION COMPARISON: PASS")




    if hasattr(model, "close_logger"):
        model.close_logger()


if __name__ == "__main__":
    main()
