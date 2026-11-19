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

    # Disable image splitting for inference experiment.
    model.backbone.processor.image_processor.do_image_splitting = False

    print("Image Splitting: OFF", flush=True)


    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    print("Running action inference...", flush=True)

    start = time.perf_counter()

    with torch.inference_mode():
        actions = model.sample_actions(
            observation=observation,
            num_steps=10,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    expected_shape = (
        1,
        config.action_horizon,
        config.action_dim,
    )

    print("Action shape:", tuple(actions.shape))
    print("Expected shape:", expected_shape)
    print("Action dtype:", actions.dtype)
    print("Finite:", torch.isfinite(actions).all().item())
    print("Action min:", actions.min().item())
    print("Action max:", actions.max().item())
    print("Action mean:", actions.mean().item())
    print("Inference time:", round(elapsed, 4), "seconds")

    if device.type == "cuda":
        peak_mb = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )
        print("Peak GPU memory:", round(peak_mb, 2), "MiB")

    assert tuple(actions.shape) == expected_shape
    assert torch.isfinite(actions).all()

    print("DROID ACTION INFERENCE: PASS")

    if hasattr(model, "close_logger"):
        model.close_logger()


if __name__ == "__main__":
    main()
