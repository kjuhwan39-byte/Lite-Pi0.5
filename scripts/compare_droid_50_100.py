
import gc
from pathlib import Path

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

    base_dir = Path(
        "outputs/lite_pi05/droid_lerobot_100steps"
    )

    paths = {
        50: base_dir / "checkpoint_step_00000050.pt",
        100: base_dir / "checkpoint_step_00000100.pt",
    }

    checkpoints = {
        step: torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
        for step, path in paths.items()
    }

    config = LitePi0Config(**checkpoints[50]["config"])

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

    for step in [50, 100]:
        print(f"\n=== STEP {step} ===")

        # Frozen VLM 초기화 조건을 동일하게 유지
        torch.manual_seed(SEED)
        model = LitePi0(config).to(device)

        missing, unexpected = model.load_state_dict(
            checkpoints[step]["model"],
            strict=False,
        )

        params = dict(model.named_parameters())

        trainable_missing = [
            k for k in missing
            if k in params and params[k].requires_grad
        ]

        assert not trainable_missing, trainable_missing
        assert not unexpected, unexpected

        results[step] = evaluate(model, loader, device)

        model.close_logger()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    loss_50 = results[50]
    loss_100 = results[100]

    improvement = (
        (loss_50 - loss_100) / loss_50 * 100
    )

    print("\n=== VALIDATION COMPARISON ===")
    print(f"Step 50  Loss: {loss_50:.6f}")
    print(f"Step 100 Loss: {loss_100:.6f}")
    print(f"Improvement  : {improvement:+.2f}%")

    if loss_100 < loss_50:
        print("Validation loss decreased.")
    else:
        print("Validation loss did not decrease.")

    print("DROID STEP 50/100 COMPARISON: PASS")


if __name__ == "__main__":
    main()
