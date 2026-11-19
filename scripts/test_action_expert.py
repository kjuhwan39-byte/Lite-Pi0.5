import torch

from openpi.models_pytorch.lite_action_expert import (
    LiteActionExpert,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    model = LiteActionExpert(
        action_dim=32,
        action_horizon=50,
        context_dim=960,
        expert_variant="dummy",
    ).to(device)

    actions = torch.randn(1, 50, 32, device=device)
    context = torch.randn(1, 64, 960, device=device)

    print("Running Forward...")
    output = model(actions, context)

    print("Velocity:", output.velocity.shape)
    print("Loss:", output.loss.shape)

    print("Running Backward...")
    output.loss.mean().backward()
    print("Backward OK")

    print("Running Sampling...")
    model.eval()
    sample = model.sample_actions(
        context,
        num_steps=2,
    )

    print("Sample:", sample.shape)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()