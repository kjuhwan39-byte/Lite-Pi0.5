
import torch

from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요합니다.")

    torch.manual_seed(42)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    config = LitePi0Config(
        num_hidden_layers=16,
        visual_tokens=64,
        token_strategy="uniform",
        action_dim=32,
        state_dim=32,
        action_horizon=50,
        context_dim=960,
        expert_variant="gemma_300m",
        vlm_dtype="bfloat16",
        freeze_vlm=True,
        flow_steps=2,
        enable_runtime_logging=False,
    )

    print("1. Loading LitePi0...")
    model = LitePi0(config).to(device)
    model.train()

    print("2. Parameter report:")
    print(model.parameter_report())

    print("3. Preparing observation...")

    observation = {
        "image": {
            "base_0_rgb": torch.randint(
                0, 256, (1, 3, 224, 224),
                dtype=torch.uint8,
            ),
        },
        "image_mask": {
            "base_0_rgb": torch.tensor([True]),
        },
        "prompt": ["Pick up the red object."],
        "state": torch.randn(1, 32),
    }

    actions = torch.randn(
        1, 50, 32, device=device,
    )

    print("4. Testing context encoding...")

    context, context_mask = model.encode_observation(
        observation
    )

    print("Context:", tuple(context.shape))
    print("Context dtype:", context.dtype)
    print("Context mask:", tuple(context_mask.shape))
    print("Valid tokens:", context_mask.sum().item())

    assert context.shape[0] == 1
    assert context.shape[-1] == 960
    assert context_mask.shape == context.shape[:2]
    assert context_mask.dtype == torch.bool

    print("5. Testing training forward...")

    output = model(
        observation=observation,
        actions=actions,
    )

    print("Loss:", output.loss.item())
    print("Velocity:", tuple(output.velocity.shape))
    print("Context length:", output.context_length)

    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)
    assert output.velocity.shape == (1, 50, 32)
    assert output.loss_per_element.shape == (1, 50, 32)

    print("6. Testing backward...")

    output.loss.backward()

    expert_grads = [
        p.grad
        for p in model.action_expert.parameters()
        if p.requires_grad and p.grad is not None
    ]

    state_grads = [
        p.grad
        for p in model.state_projection.parameters()
        if p.requires_grad and p.grad is not None
    ]

    assert expert_grads, "Action Expert gradients missing"
    assert state_grads, "State Projection gradients missing"

    assert all(torch.isfinite(g).all() for g in expert_grads)
    assert all(torch.isfinite(g).all() for g in state_grads)

    print("Backward: PASSED")

    print("7. Testing action sampling...")

    model.eval()

    with torch.inference_mode():
        sampled_actions = model.sample_actions(
            observation=observation,
            num_steps=2,
        )

    print("Sample:", tuple(sampled_actions.shape))

    assert sampled_actions.shape == (1, 50, 32)
    assert torch.isfinite(sampled_actions).all()

    print("8. GPU memory:")

    print(
        "Peak allocated (GB):",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3,
        ),
    )

    model.close_logger()

    print("\nLITE PI0 INTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()
