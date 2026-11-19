
import torch
from torch.utils.data import DataLoader

from prepare_droid_lerobot import DroidLeRobotDataset
from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)


def main():
    assert torch.cuda.is_available(), "CUDA GPU가 필요합니다."

    device = torch.device("cuda")
    torch.manual_seed(42)

    dataset = DroidLeRobotDataset(
        split="train",
        horizon=50,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(loader))
    raw_obs = batch["observation"]

    observation = {
        "image": {
            key: value.to(device)
            for key, value in raw_obs["image"].items()
        },
        "image_mask": {
            key: value.to(device)
            for key, value in raw_obs["image_mask"].items()
        },
        "state": raw_obs["state"].to(device),
        "prompt": list(raw_obs["prompt"]),
    }

    actions = batch["actions"].to(device)
    action_mask = batch["action_mask"].to(device)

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

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.01,
    )

    # 실제 업데이트 여부 확인을 위한 파라미터 백업
    target = next(
        p for p in model.parameters()
        if p.requires_grad
    )
    before = target.detach().clone()

    optimizer.zero_grad(set_to_none=True)

    print("Running forward...")
    output = model(
        observation=observation,
        actions=actions,
        action_mask=action_mask,
    )

    loss = output.loss
    print("Loss:", loss.item())
    print("Context length:", output.context_length)

    assert torch.isfinite(loss).item()

    print("Running backward...")
    loss.backward()

    grad_count = sum(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )

    print("Parameters with gradients:", grad_count)
    assert grad_count > 0

    print("Running optimizer step...")
    optimizer.step()

    delta = (
        target.detach() - before
    ).abs().max().item()

    print("Max parameter change:", delta)

    assert delta > 0, "Optimizer did not update parameters"

    print(
        "GPU peak allocated (GB):",
        round(
            torch.cuda.max_memory_allocated() / 1024**3,
            3,
        ),
    )

    model.close_logger()
    print("DROID TRAIN STEP: PASS")


if __name__ == "__main__":
    main()
