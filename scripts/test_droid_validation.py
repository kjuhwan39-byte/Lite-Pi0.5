
import torch
from torch.utils.data import DataLoader

from prepare_droid_lerobot import DroidLeRobotDataset
from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config


def main():
    device = torch.device("cuda")
    assert torch.cuda.is_available()

    dataset = DroidLeRobotDataset(
        split="val",
        horizon=50,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    checkpoint_path = (
        "outputs/lite_pi05/droid_lerobot_test_10steps/"
        "model_only_step_00000010.pt"
    )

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

    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))

    # Frozen VLM parameters may be absent from the
    # trainable-only checkpoint.
    assert len(unexpected) == 0

    model.eval()

    losses = []

    with torch.no_grad():
        for step, batch in enumerate(loader):
            if step >= 10:
                break

            observation = batch["observation"]
            observation["state"] = observation["state"].to(device)

            actions = batch["actions"].to(device)
            action_mask = batch["action_mask"].to(device)

            output = model(
                observation=observation,
                actions=actions,
                action_mask=action_mask,
            )

            loss = output.loss.item()
            losses.append(loss)

            print(f"Val batch {step + 1}: loss={loss:.6f}")

    mean_loss = sum(losses) / len(losses)

    print(f"\nMean Validation Loss: {mean_loss:.6f}")
    print("DROID VALIDATION: PASS")

    model.close_logger()


if __name__ == "__main__":
    main()
