
import gc
import statistics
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

TOKEN_SETTINGS = (32, 64, 128)
WARMUP_RUNS = 10
MEASURE_RUNS = 30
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


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_call(fn, device):
    synchronize(device)
    start = time.perf_counter()
    result = fn()
    synchronize(device)
    return result, time.perf_counter() - start


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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

    batch = next(iter(DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )))

    observation = move_to_device(
        batch["observation"], device
    )

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    noise = torch.randn(
        (
            1,
            base_config.action_horizon,
            base_config.action_dim,
        ),
        generator=generator,
    ).to(device)

    for token_count in TOKEN_SETTINGS:
        print(
            f"\n=== TOKENS {token_count} ===",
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

        # Record backbone time without changing its outputs.
        backbone_times = []
        original_forward = model.backbone.forward

        def measured_backbone_forward(*args, **kwargs):
            output, elapsed = timed_call(
                lambda: original_forward(*args, **kwargs),
                device,
            )
            backbone_times.append(elapsed)
            return output

        model.backbone.forward = measured_backbone_forward

        # Record ODE sampling time.
        ode_times = []
        original_sampling = model.action_expert.sample_actions

        def measured_sampling(*args, **kwargs):
            output, elapsed = timed_call(
                lambda: original_sampling(*args, **kwargs),
                device,
            )
            ode_times.append(elapsed)
            return output

        model.action_expert.sample_actions = measured_sampling

        total_times = []
        encoding_times = []

        with torch.inference_mode():
            for _ in range(WARMUP_RUNS):
                model.sample_actions(
                    observation=observation,
                    noise=noise,
                    num_steps=ODE_STEPS,
                )

            # Exclude warmup measurements.
            backbone_times.clear()
            ode_times.clear()

            for _ in range(MEASURE_RUNS):
                synchronize(device)
                start = time.perf_counter()

                context, context_mask = model._encode_context(
                    observation
                )

                synchronize(device)
                encoded_at = time.perf_counter()

                actions = model.action_expert.sample_actions(
                    context=context,
                    context_mask=context_mask,
                    noise=noise,
                    num_steps=ODE_STEPS,
                )

                synchronize(device)
                end = time.perf_counter()

                assert torch.isfinite(actions).all()

                encoding_times.append(encoded_at - start)
                total_times.append(end - start)

        backbone_mean = statistics.mean(backbone_times)
        encoding_mean = statistics.mean(encoding_times)
        ode_mean = statistics.mean(ode_times)
        total_mean = statistics.mean(total_times)

        context_mean = encoding_mean - backbone_mean
        overhead_mean = total_mean - encoding_mean - ode_mean

        print(f"Backbone:     {backbone_mean:.4f}s")
        print(f"Context Prep: {context_mean:.4f}s")
        print(f"Action ODE:   {ode_mean:.4f}s")
        print(f"Overhead:     {overhead_mean:.4f}s")
        print(f"Total:        {total_mean:.4f}s")

        print(
            f"Context length: {context.shape[1]} tokens"
        )

        # Restore original methods before cleanup.
        model.backbone.forward = original_forward
        model.action_expert.sample_actions = original_sampling

        if hasattr(model, "close_logger"):
            model.close_logger()

        del model
        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()

    print("\nINFERENCE STAGE PROFILING: PASS")


if __name__ == "__main__":
    main()
