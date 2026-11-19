
import torch

from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)


def main():
    assert torch.cuda.is_available(), "CUDA GPU가 필요합니다."

    device = torch.device("cuda")

    # 실제 DROID 학습 샘플 로드
    sample = torch.load(
        "data/droid_lerobot_test/episode_0_frame_0.pt",
        map_location="cpu",
        weights_only=True,
    )

    raw_obs = sample["observation"]

    observation = {
        "image": {
            key: value.unsqueeze(0).to(device)
            for key, value in raw_obs["image"].items()
        },
        "image_mask": {
            key: torch.tensor(
                [value],
                dtype=torch.bool,
                device=device,
            )
            for key, value in raw_obs["image_mask"].items()
        },
        "state": raw_obs["state"].unsqueeze(0).to(device),
        "prompt": [raw_obs["prompt"]],
    }

    actions = sample["actions"].unsqueeze(0).to(device)
    action_mask = sample["action_mask"].unsqueeze(0).to(device)

    # 기존 통합 테스트와 동일한 구성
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
    )

    print("Initializing LitePi0...")
    model = LitePi0(config).to(device)
    model.train()

    print("Running forward...")
    output = model(
        observation=observation,
        actions=actions,
        action_mask=action_mask,
    )

    loss = output.loss

    print("Loss:", loss.item())
    print("Context length:", output.context_length)

    assert torch.isfinite(loss).item(), "Loss is not finite"

    print("Running backward...")
    loss.backward()

    grad_count = sum(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )

    print("Parameters with gradients:", grad_count)
    assert grad_count > 0, "No gradients computed"

    print(
        "GPU allocated (GB):",
        round(torch.cuda.memory_allocated() / 1024**3, 3),
    )
    print(
        "GPU peak allocated (GB):",
        round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    )

    model.close_logger()
    print("DROID Forward/Backward: PASS")


if __name__ == "__main__":
    main()
