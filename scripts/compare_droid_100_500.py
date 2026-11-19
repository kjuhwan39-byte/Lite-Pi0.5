
import gc
from pathlib import Path
from dataclasses import asdict

import torch
from torch.utils.data import DataLoader

from prepare_droid_lerobot import DroidLeRobotDataset
from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)


CHECKPOINT_PATH = Path(
    "outputs/lite_pi05/droid_lerobot_test_10steps/"
    "model_only_step_00000010.pt"
)

SEED = 42
NUM_BATCHES = None
BATCH_SIZE = 2



def evaluate(model, loader, device):
    model.eval()

    weighted_loss_sum = 0.0
    total_valid_elements = 0
    total_samples = 0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if NUM_BATCHES is not None and i >= NUM_BATCHES:
                break

            observation = batch["observation"]

            observation = {
                "image": observation["image"],
                "image_mask": observation["image_mask"],
                "state": observation["state"].to(device),
                "prompt": list(observation["prompt"]),
            }

            actions = batch["actions"].to(device)
            action_mask = batch["action_mask"].to(device)

            # 체크포인트 간 동일한 noise/timestep 사용
            generator = torch.Generator(device="cpu")
            generator.manual_seed(SEED + i)

            noise = torch.randn(
                actions.shape,
                generator=generator,
            ).to(device)

            timestep = torch.rand(
                actions.shape[0],
                generator=generator,
            ).to(device)

            output = model(
                observation=observation,
                actions=actions,
                action_mask=action_mask,
                noise=noise,
                timestep=timestep,
            )

            loss = output.loss.item()
            assert torch.isfinite(output.loss).item()

            valid_elements = int(action_mask.sum().item())

            weighted_loss_sum += loss * valid_elements
            total_valid_elements += valid_elements
            total_samples += actions.shape[0]

            if (i + 1) % 50 == 0:
                print(
                    f"  Batch {i + 1}: "
                    f"samples={total_samples}, "
                    f"loss={loss:.6f}"
                )

    mean_loss = weighted_loss_sum / total_valid_elements

    print(f"Evaluated samples: {total_samples}")
    print(f"Valid action elements: {total_valid_elements}")
    print(f"Mean validation loss: {mean_loss:.6f}")

    return mean_loss





def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda")

    checkpoint_paths = {
        100: Path(
            "outputs/lite_pi05/droid_lerobot_100steps/"
            "checkpoint_step_00000100.pt"
        ),
        200: Path(
            "outputs/lite_pi05/droid_lerobot_500steps/"
            "checkpoint_step_00000200.pt"
        ),
        300: Path(
            "outputs/lite_pi05/droid_lerobot_500steps/"
            "checkpoint_step_00000300.pt"
        ),
        400: Path(
            "outputs/lite_pi05/droid_lerobot_500steps/"
            "checkpoint_step_00000400.pt"
        ),
        500: Path(
            "outputs/lite_pi05/droid_lerobot_500steps/"
            "checkpoint_step_00000500.pt"
        ),
    }

    # 먼저 파일 존재 여부 확인
    for step, path in checkpoint_paths.items():
        assert path.is_file(), (
            f"Missing checkpoint at step {step}: {path}"
        )

    # 설정은 Step 100 체크포인트에서 가져옴
    reference_checkpoint = torch.load(
        checkpoint_paths[100],
        map_location="cpu",
        weights_only=True,
    )

    config = LitePi0Config(
        **reference_checkpoint["config"]
    )

    del reference_checkpoint

    dataset = DroidLeRobotDataset(
        split="val",
        horizon=config.action_horizon,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    results = {}

    for step, path in checkpoint_paths.items():
        print(f"\n=== STEP {step} ===", flush=True)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["config"] == asdict(config), (
            f"Config mismatch at step {step}"
        )

        # 동일한 초기화 시드 사용
        torch.manual_seed(SEED)

        model = LitePi0(config).to(device)

        missing, unexpected = model.load_state_dict(
            checkpoint["model"],
            strict=False,
        )

        parameters = dict(model.named_parameters())

        trainable_missing = [
            name
            for name in missing
            if (
                name in parameters
                and parameters[name].requires_grad
            )
        ]

        assert not trainable_missing, (
            f"Trainable weights missing: "
            f"{trainable_missing[:10]}"
        )

        assert not unexpected, unexpected

        # 동일한 validation 데이터 및 noise/timestep
        results[step] = evaluate(
            model,
            loader,
            device,
        )

        model.close_logger()
        del model, checkpoint

        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== FULL VALIDATION COMPARISON ===")

    for step, loss in results.items():
        print(f"Step {step:3d}: {loss:.6f}")

    baseline = results[100]
    final = results[500]

    improvement = (
        (baseline - final) / baseline * 100
    )

    best_step = min(results, key=results.get)

    print(f"\nStep 100 -> 500: {improvement:+.2f}%")
    print(
        f"Best checkpoint: Step {best_step} "
        f"(loss={results[best_step]:.6f})"
    )

    print("DROID 100-500 VALIDATION: PASS")


if __name__ == "__main__":
    main()
