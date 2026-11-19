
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
NUM_BATCHES = 10
BATCH_SIZE = 2


def evaluate(model, batches, device):
    model.eval()
    losses = []

    with torch.no_grad():
        for i, batch in enumerate(batches):
            observation = batch["observation"]

            observation = {
                "image": observation["image"],
                "image_mask": observation["image_mask"],
                "state": observation["state"].to(device),
                "prompt": list(observation["prompt"]),
            }

            actions = batch["actions"].to(device)
            action_mask = batch["action_mask"].to(device)

            # 두 모델에 동일한 noise/timestep 적용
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

            losses.append(loss)

            print(f"  Batch {i + 1}: {loss:.6f}")

    return losses


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda")

    torch.manual_seed(SEED)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    config = LitePi0Config(**checkpoint["config"])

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

    # 동일한 배치를 두 모델에서 재사용
    batches = []
    for i, batch in enumerate(loader):
        if i >= NUM_BATCHES:
            break
        batches.append(batch)

    print("\n=== BEFORE TRAINING ===")

    # 학습 전 초기 모델
    torch.manual_seed(SEED)
    before_model = LitePi0(config).to(device)

    before_losses = evaluate(
        before_model, batches, device
    )

    before_model.close_logger()
    del before_model
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== AFTER 10 STEPS ===")

    # 동일한 초기화 조건으로 모델 생성
    torch.manual_seed(SEED)
    after_model = LitePi0(config).to(device)

    missing, unexpected = after_model.load_state_dict(
        checkpoint["model"],
        strict=False,
    )

    params = dict(after_model.named_parameters())
    trainable_missing = [
        k for k in missing
        if k in params and params[k].requires_grad
    ]

    assert not trainable_missing
    assert not unexpected

    after_losses = evaluate(
        after_model, batches, device
    )

    after_model.close_logger()

    before_mean = sum(before_losses) / len(before_losses)
    after_mean = sum(after_losses) / len(after_losses)

    improvement = (
        (before_mean - after_mean) / before_mean * 100
    )

    print("\n=== COMPARISON ===")
    print(f"Before: {before_mean:.6f}")
    print(f"After : {after_mean:.6f}")
    print(f"Change: {improvement:+.2f}%")

    if after_mean < before_mean:
        print("Validation loss decreased.")
    else:
        print("Validation loss did not decrease.")

    print("DROID BEFORE/AFTER COMPARISON: PASS")


if __name__ == "__main__":
    main()
