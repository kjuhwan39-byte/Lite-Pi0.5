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

VISUAL_TOKENS = 64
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

    config = replace(
        base_config,
        visual_tokens=VISUAL_TOKENS,
        token_strategy="uniform",
        enable_runtime_logging=False,
    )

    dataset = DroidLeRobotDataset(
        "val",
        "data/droid_lerobot",
        horizon=config.action_horizon,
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
            config.action_horizon,
            config.action_dim,
        ),
        generator=generator,
        dtype=torch.float32,
    ).to(device)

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

    multimodal_model = model.backbone.model.model

    components = {
        "Vision Encoder": multimodal_model.vision_model,
        "Connector": multimodal_model.connector,
        "Language Model": multimodal_model.text_model,
    }

    timings = {
        name: [] for name in components
    }
    timings["Action ODE"] = []
    timings["Total"] = []

    handles = []
    starts = {}

    # Hooks measure actual module invocations.
    for name, module in components.items():

        def pre_hook(mod, args, name=name):
            synchronize(device)
            starts[name] = time.perf_counter()

        def post_hook(mod, args, output, name=name):
            synchronize(device)
            elapsed = time.perf_counter() - starts[name]
            timings[name].append(elapsed)

        handles.append(
            module.register_forward_pre_hook(pre_hook)
        )
        handles.append(
            module.register_forward_hook(post_hook)
        )


    # Profile input preprocessing without modifying model source.
    backbone = model.backbone

    original_make_conversations = backbone._make_conversations
    original_apply_chat_template = backbone.processor.apply_chat_template
    original_prepare_inputs = backbone._prepare_model_inputs

    timings["Make Conversations"] = []
    timings["Chat Template"] = []
    timings["Prepare Inputs"] = []

    def timed_make_conversations(*args, **kwargs):
        synchronize(device)
        start = time.perf_counter()
        result = original_make_conversations(*args, **kwargs)
        synchronize(device)
        timings["Make Conversations"].append(
            time.perf_counter() - start
        )
        return result

    def timed_apply_chat_template(*args, **kwargs):
        synchronize(device)
        start = time.perf_counter()
        result = original_apply_chat_template(*args, **kwargs)
        synchronize(device)
        timings["Chat Template"].append(
            time.perf_counter() - start
        )
        return result

    def timed_prepare_inputs(*args, **kwargs):
        synchronize(device)
        start = time.perf_counter()
        result = original_prepare_inputs(*args, **kwargs)
        synchronize(device)
        timings["Prepare Inputs"].append(
            time.perf_counter() - start
        )
        return result

    backbone._make_conversations = timed_make_conversations
    backbone.processor.apply_chat_template = timed_apply_chat_template
    backbone._prepare_model_inputs = timed_prepare_inputs

    original_sampling = model.action_expert.sample_actions

    def measured_sampling(*args, **kwargs):
        synchronize(device)
        start = time.perf_counter()

        output = original_sampling(*args, **kwargs)

        synchronize(device)
        timings["Action ODE"].append(
            time.perf_counter() - start
        )

        return output

    model.action_expert.sample_actions = measured_sampling

    with torch.inference_mode():
        print("=== WARMUP ===", flush=True)

        for _ in range(WARMUP_RUNS):
            model.sample_actions(
                observation=observation,
                noise=noise,
                num_steps=ODE_STEPS,
            )

        # Remove warmup measurements.
        for values in timings.values():
            values.clear()

        print("=== MEASUREMENT ===", flush=True)

        for i in range(MEASURE_RUNS):
            synchronize(device)
            start = time.perf_counter()

            actions = model.sample_actions(
                observation=observation,
                noise=noise,
                num_steps=ODE_STEPS,
            )

            synchronize(device)
            elapsed = time.perf_counter() - start

            timings["Total"].append(elapsed)

            assert torch.isfinite(actions).all()

            print(
                f"Run {i + 1:02d}/{MEASURE_RUNS} "
                f"| Total={elapsed:.4f}s",
                flush=True,
            )

    print("\n=== SMOLVLM2 COMPONENT PROFILE ===")

    for name, values in timings.items():
        if values:
            print(
                f"{name:16s} | "
                f"Calls={len(values):3d} | "
                f"Mean={statistics.mean(values):.4f}s | "
                f"Std={statistics.stdev(values):.4f}s"
                if len(values) > 1
                else
                f"{name:16s} | "
                f"Calls={len(values):3d} | "
                f"Mean={statistics.mean(values):.4f}s"
            )
        else:
            print(f"{name:16s} | NOT CALLED")

    print("\nSMOLVLM2 COMPONENT PROFILE: PASS")

    for handle in handles:
        handle.remove()

    model.action_expert.sample_actions = original_sampling

    if hasattr(model, "close_logger"):
        model.close_logger()

    del model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
