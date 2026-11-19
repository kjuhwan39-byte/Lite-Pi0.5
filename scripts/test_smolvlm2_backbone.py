
import torch
from openpi.models_pytorch.smolvlm2_backbone import (
    SmolVLM2Backbone,
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")

    print("1. Loading SmolVLM2Backbone...")

    backbone = SmolVLM2Backbone(
        num_hidden_layers=16,
        dtype="bfloat16",
        freeze=True,
    ).to(device)

    backbone.eval()

    print("2. Checking model configuration...")

    report = backbone.parameter_report()
    print("Parameter report:", report)

    assert report["active_text_layers"] == 16
    assert report["trainable_parameters"] == 0

    print("3. Preparing dummy observation...")

    # One image, batch size 1
    image = torch.randint(
        low=0,
        high=256,
        size=(1, 3, 224, 224),
        dtype=torch.uint8,
    )

    observation = {
        "image": {
            "base_0_rgb": image,
        },
        "image_mask": {
            "base_0_rgb": torch.tensor([True]),
        },
        "prompt": ["Pick up the red object."],
    }

    print("4. Running forward...")

    with torch.inference_mode():
        output = backbone(observation)

    for key, value in output.items():
        print(f"{key}: {tuple(value.shape)}")

    context = output["context"]
    visual_mask = output["visual_token_mask"]
    text_mask = output["text_token_mask"]

    assert context.ndim == 3
    assert context.shape[0] == 1
    assert context.shape[-1] == backbone.hidden_size
    assert visual_mask.shape == context.shape[:2]
    assert text_mask.shape == context.shape[:2]

    print("5. Extracting visual tokens...")

    visual_tokens, visual_attention_mask = (
        backbone.extract_visual_tokens(
            context,
            visual_mask,
        )
    )

    print("Visual tokens:", visual_tokens.shape)
    print(
        "Valid visual tokens:",
        visual_attention_mask.sum().item(),
    )

    print("6. Extracting text tokens...")

    text_tokens, text_attention_mask = (
        backbone.extract_text_tokens(
            context,
            text_mask,
        )
    )

    print("Text tokens:", text_tokens.shape)
    print(
        "Valid text tokens:",
        text_attention_mask.sum().item(),
    )

    print("7. Checking GPU memory...")

    print(
        "Peak allocated GPU memory (GB):",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            3,
        ),
    )

    print("BACKBONE TEST PASSED")


if __name__ == "__main__":
    main()
