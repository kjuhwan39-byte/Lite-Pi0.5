import statistics
import time

import torch
from torch.utils.data import DataLoader

from openpi.models_pytorch.lite_pi0 import LitePi0, LitePi0Config
from prepare_droid_lerobot import DroidLeRobotDataset


dataset = DroidLeRobotDataset(
    "val",
    "data/droid_lerobot",
    horizon=50,
)

batch = next(iter(DataLoader(
    dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
)))

model = LitePi0(
    LitePi0Config(enable_runtime_logging=False)
)
model.eval()

processor = model.backbone.processor

conversations = model.backbone._make_conversations(
    batch["observation"]
)

original_splitting = processor.image_processor.do_image_splitting

try:
    for enabled in [True, False]:
        processor.image_processor.do_image_splitting = enabled

        times = []

        with torch.inference_mode():
            for i in range(15):
                start = time.perf_counter()

                encoded = processor.apply_chat_template(
                    conversations,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True,
                )

                elapsed = time.perf_counter() - start

                if i >= 5:
                    times.append(elapsed)

        print(f"\n=== IMAGE SPLITTING {enabled} ===")
        print(
            "pixel_values:",
            tuple(encoded["pixel_values"].shape)
        )
        print(
            "input_ids:",
            tuple(encoded["input_ids"].shape)
        )
        print(
            f"Mean processor time: "
            f"{statistics.mean(times):.4f}s"
        )
        print(
            f"Std processor time: "
            f"{statistics.stdev(times):.4f}s"
        )

finally:
    processor.image_processor.do_image_splitting = original_splitting
    model.close_logger()
