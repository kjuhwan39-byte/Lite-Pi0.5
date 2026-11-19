import torch
from transformers import (
    AutoProcessor,
    SmolVLMForConditionalGeneration,
)


def main():
    model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

    print("CUDA:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 찾을 수 없습니다.")

    print("Loading Processor...")
    processor = AutoProcessor.from_pretrained(
        model_id
    )

    print("Loading SmolVLM2...")
    model = SmolVLMForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda")

    model.eval()

    print("Model loaded successfully")
    print("Model type:", type(model).__name__)
    print("Processor type:", type(processor).__name__)

    print(
        "GPU Memory:",
        round(
            torch.cuda.memory_allocated() / 1024**3,
            3,
        ),
        "GB",
    )

    print("SMOLVLM2 LOAD TEST PASSED")


if __name__ == "__main__":
    main()