
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from transformers.models.smolvlm.modeling_smolvlm import (
    SmolVLMForConditionalGeneration,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

DEFAULT_IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


def _image_to_pil(value: Any) -> Image.Image:
    """
    Convert an image into RGB PIL format.

    Supported input:
        - PIL.Image
        - NumPy HWC
        - NumPy CHW
        - Torch HWC
        - Torch CHW

    Supported floating-point ranges:
        - [-1, 1]
        - [0, 1]
        - [0, 255]

    The output is always uint8 RGB.
    """

    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()

    array = np.asarray(value)

    if array.ndim != 3:
        raise ValueError(
            f"Expected rank-3 image, received shape {array.shape}"
        )

    # Detect CHW format.
    if (
        array.shape[0] in (1, 3, 4)
        and array.shape[-1] not in (1, 3, 4)
    ):
        array = np.transpose(array, (1, 2, 0))

    # Convert grayscale to RGB.
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=-1)

    # Remove alpha channel if present.
    if array.shape[-1] == 4:
        array = array[..., :3]

    if array.shape[-1] != 3:
        raise ValueError(
            f"Expected 1, 3, or 4 channels, received {array.shape}"
        )

    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(
            array,
            nan=0.0,
            posinf=255.0,
            neginf=0.0,
        )

        min_value = float(array.min())
        max_value = float(array.max())

        # OpenPI images may be normalized to [-1, 1].
        if min_value < 0.0 and max_value <= 1.5:
            array = (array + 1.0) * 127.5

        # Images in [0, 1].
        elif min_value >= 0.0 and max_value <= 1.5:
            array = array * 255.0

        array = np.clip(array, 0.0, 255.0)
        array = array.astype(np.uint8)

    else:
        array = np.clip(array, 0, 255).astype(np.uint8)

    return Image.fromarray(array, mode="RGB")


def _item_at(
    value: Any,
    index: int,
    batch_size: int,
) -> Any:
    """
    Extract one sample from a batched value when applicable.
    """

    if torch.is_tensor(value):
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[index]
        return value

    if isinstance(value, np.ndarray):
        if value.ndim > 0 and value.shape[0] == batch_size:
            return value[index]
        return value

    if isinstance(value, (list, tuple)):
        if len(value) == batch_size:
            return value[index]

    return value


def _as_bool(value: Any) -> bool:
    """
    Convert scalar mask values to Python bool.
    """

    if torch.is_tensor(value):
        return bool(value.detach().cpu().item())

    if isinstance(value, np.ndarray):
        return bool(value.item())

    return bool(value)


class SmolVLM2Backbone(nn.Module):
    """
    SmolVLM2 backbone for Lite-Pi0.5.

    Architecture:
        DROID camera images + language instruction
                         |
                         v
                      Processor
                         |
                         v
                      SmolVLM2
                         |
                         v
                  Multimodal hidden states
                         |
              +----------+----------+
              |                     |
              v                     v
         Visual tokens          Text tokens
              |
              v
       Visual Token Reduction
              |
              v
         Action Expert

    Input observation:
        {
            "image": {
                "base_0_rgb": Tensor or ndarray,
                "left_wrist_0_rgb": Tensor or ndarray,
                "right_wrist_0_rgb": Tensor or ndarray,
            },
            "image_mask": {
                "base_0_rgb": Tensor or bool,
                ...
            },
            "prompt": list[str] or str,
            "state": Tensor
        }

    The state is intentionally not consumed here.
    It must be handled by the Lite-Pi0.5 policy/model integration.

    Output:
        {
            "context": [B, L, D],
            "attention_mask": [B, L],
            "input_ids": [B, L],
            "visual_token_mask": [B, L],
            "text_token_mask": [B, L]
        }

    Notes:
        - Text decoder layers are physically truncated.
        - The original checkpoint is loaded after changing the config.
        - The model returns hidden states without vocabulary logits.
        - The processor currently performs PIL conversion on CPU.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        num_hidden_layers: int = 16,
        dtype: str = "bfloat16",
        freeze: bool = True,
        image_keys: Sequence[str] = DEFAULT_IMAGE_KEYS,
        use_cache: bool = False,
    ) -> None:
        super().__init__()

        if num_hidden_layers not in (16, 24, 32):
            raise ValueError(
                "num_hidden_layers must be one of 16, 24, or 32."
            )

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }

        if dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype '{dtype}'. "
                f"Choose from {tuple(dtype_map.keys())}."
            )

        self.model_id = model_id
        self.num_hidden_layers = int(num_hidden_layers)
        self.image_keys = tuple(image_keys)
        self.compute_dtype = dtype_map[dtype]
        self.freeze_backbone = bool(freeze)
        self.use_cache = bool(use_cache)

        logger.info(
            "Loading SmolVLM2 backbone: %s",
            self.model_id,
        )

        # ---------------------------------------------------------
        # 1. Load model configuration.
        # ---------------------------------------------------------

        config = AutoConfig.from_pretrained(self.model_id)

        if not hasattr(config, "text_config"):
            raise RuntimeError(
                "Checkpoint does not contain text_config. "
                "Expected a SmolVLM2 checkpoint."
            )

        source_depth = int(
            config.text_config.num_hidden_layers
        )

        if self.num_hidden_layers > source_depth:
            raise ValueError(
                f"Requested {self.num_hidden_layers} layers, "
                f"but checkpoint only contains {source_depth}."
            )

        # Physically truncate the text decoder before loading weights.
        config.text_config.num_hidden_layers = (
            self.num_hidden_layers
        )

        # ---------------------------------------------------------
        # 2. Load processor.
        # ---------------------------------------------------------

        self.processor = AutoProcessor.from_pretrained(
            self.model_id
        )

        # ---------------------------------------------------------
        # 3. Load SmolVLM2 model.
        # ---------------------------------------------------------

        self.model = (
            SmolVLMForConditionalGeneration.from_pretrained(
                self.model_id,
                config=config,
                torch_dtype=self.compute_dtype,
                low_cpu_mem_usage=True,
            )
        )

        # ---------------------------------------------------------
        # 4. Verify physical layer truncation.
        # ---------------------------------------------------------

        try:
            layers = self.model.model.text_model.layers
        except AttributeError as exc:
            raise RuntimeError(
                "Unexpected SmolVLM model structure. "
                "Expected model.model.text_model.layers."
            ) from exc

        actual_depth = len(layers)

        if actual_depth != self.num_hidden_layers:
            raise RuntimeError(
                "Physical layer truncation failed. "
                f"Expected {self.num_hidden_layers}, "
                f"received {actual_depth}."
            )

        self.hidden_size = int(
            config.text_config.hidden_size
        )

        self.source_depth = source_depth

        # ---------------------------------------------------------
        # 5. Find image token ID.
        # ---------------------------------------------------------

        self.image_token_id = self._resolve_image_token_id()

        if self.image_token_id is None:
            logger.warning(
                "Could not resolve image_token_id. "
                "Visual token extraction will be unavailable "
                "until the token ID is configured."
            )

        # ---------------------------------------------------------
        # 6. Freeze backbone if requested.
        # ---------------------------------------------------------

        if self.freeze_backbone:
            self.requires_grad_(False)
            self.model.eval()

        logger.info(
            "SmolVLM2 loaded: source_depth=%d, active_depth=%d, "
            "hidden_size=%d, dtype=%s, frozen=%s",
            self.source_depth,
            self.num_hidden_layers,
            self.hidden_size,
            dtype,
            self.freeze_backbone,
        )

    def _resolve_image_token_id(self) -> Optional[int]:
        """
        Resolve the image token ID from model config or tokenizer.
        """

        candidates = [
            getattr(self.model.config, "image_token_id", None),
            getattr(
                getattr(self.model.config, "text_config", None),
                "image_token_id",
                None,
            ),
        ]

        tokenizer = getattr(self.processor, "tokenizer", None)

        if tokenizer is not None:
            try:
                candidates.append(
                    tokenizer.convert_tokens_to_ids("<image>")
                )
            except Exception:
                pass

        unk_id = None

        if tokenizer is not None:
            unk_id = getattr(tokenizer, "unk_token_id", None)

        for candidate in candidates:
            if candidate is None:
                continue

            candidate = int(candidate)

            if unk_id is not None and candidate == unk_id:
                continue

            return candidate

        return None

    def train(self, mode: bool = True):
        """
        Keep a frozen backbone in evaluation mode.
        """

        super().train(mode)

        if self.freeze_backbone:
            self.model.eval()

        return self

    @staticmethod
    def _prompts(
        prompt: Any,
        batch_size: int,
    ) -> list[str]:
        """
        Normalize prompts into a list of strings.
        """

        if prompt is None:
            prompt = ""

        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")

        if isinstance(prompt, str):
            return [prompt] * batch_size

        if torch.is_tensor(prompt):
            prompt = prompt.detach().cpu().tolist()

        elif isinstance(prompt, np.ndarray):
            prompt = prompt.tolist()

        if not isinstance(prompt, (list, tuple)):
            prompt = [prompt]

        prompts = []

        for item in prompt:
            if isinstance(item, bytes):
                item = item.decode("utf-8")

            prompts.append(str(item))

        if len(prompts) == 1 and batch_size > 1:
            prompts = prompts * batch_size

        if len(prompts) != batch_size:
            raise ValueError(
                f"Prompt batch size {len(prompts)} "
                f"does not match image batch size {batch_size}."
            )

        return prompts

    @staticmethod
    def _infer_batch_size(images: Mapping[str, Any],
                          image_keys: Sequence[str]) -> int:
        """
        Infer batch size from the first available camera.
        """

        first_key = next(
            (key for key in image_keys if key in images),
            None,
        )

        if first_key is None:
            raise KeyError(
                f"No expected camera found. "
                f"Expected one of {tuple(image_keys)}."
            )

        first = images[first_key]

        if torch.is_tensor(first):
            if first.ndim == 4:
                return int(first.shape[0])
            return 1

        if isinstance(first, np.ndarray):
            if first.ndim == 4:
                return int(first.shape[0])
            return 1

        if isinstance(first, (list, tuple)):
            return len(first)

        return 1

    def _make_conversations(
        self,
        observation: Mapping[str, Any],
    ) -> list[list[dict[str, Any]]]:
        """
        Construct SmolVLM2 chat conversations from OpenPI inputs.
        """

        images = observation.get("image")

        if not isinstance(images, Mapping):
            raise TypeError(
                "observation['image'] must be a mapping "
                "from camera names to image tensors."
            )

        batch_size = self._infer_batch_size(
            images,
            self.image_keys,
        )

        prompts = self._prompts(
            observation.get("prompt", ""),
            batch_size,
        )

        masks = observation.get("image_mask", {})

        if masks is None:
            masks = {}

        if not isinstance(masks, Mapping):
            raise TypeError(
                "observation['image_mask'] must be a mapping."
            )

        conversations = []

        for batch_index in range(batch_size):
            content = []

            for camera_key in self.image_keys:
                if camera_key not in images:
                    continue

                mask_value = _item_at(
                    masks.get(camera_key, True),
                    batch_index,
                    batch_size,
                )

                if not _as_bool(mask_value):
                    continue

                image_value = _item_at(
                    images[camera_key],
                    batch_index,
                    batch_size,
                )

                pil_image = _image_to_pil(image_value)

                content.append(
                    {
                        "type": "image",
                        "image": pil_image,
                    }
                )

            if len(content) == 0:
                raise ValueError(
                    f"Sample {batch_index} has no valid camera image."
                )

            content.append(
                {
                    "type": "text",
                    "text": prompts[batch_index],
                }
            )

            conversations.append(
                [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]
            )

        return conversations

    def _prepare_model_inputs(
        self,
        observation: Mapping[str, Any],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """
        Convert observations into processor tensors.
        """

        conversations = self._make_conversations(observation)

        encoded = self.processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )

        model_inputs = {}

        for key, value in encoded.items():
            if not torch.is_tensor(value):
                continue
            
            # Image tensors must match the vision encoder dtype.
            if key == "pixel_values":
                model_inputs[key] = value.to(
                    device=device,
                    dtype=self.compute_dtype,
                    non_blocking=True,
                )
            else:
                # Keep input_ids and attention masks in their
                # original integer/bool dtypes.
                model_inputs[key] = value.to(
                    device=device,
                    non_blocking=True,
                )

        if "input_ids" not in model_inputs:
            raise RuntimeError(
                "Processor did not return input_ids."
            )

        return model_inputs

    def _make_token_masks(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Create visual and text token masks.

        visual_token_mask:
            True at image token positions.

        text_token_mask:
            True at valid non-image token positions.
        """

        if self.image_token_id is None:
            visual_token_mask = torch.zeros_like(
                input_ids,
                dtype=torch.bool,
            )
        else:
            visual_token_mask = (
                input_ids == self.image_token_id
            )

        valid_mask = attention_mask.bool()

        visual_token_mask = (
            visual_token_mask & valid_mask
        )

        text_token_mask = (
            valid_mask & ~visual_token_mask
        )

        return visual_token_mask, text_token_mask

    def forward(
        self,
        observation: Mapping[str, Any],
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through SmolVLM2.

        Returns multimodal hidden states and token masks.
        """

        if not isinstance(observation, Mapping):
            raise TypeError(
                "observation must be a mapping."
            )

        device = next(
            self.model.parameters()
        ).device

        model_inputs = self._prepare_model_inputs(
            observation=observation,
            device=device,
        )

        input_ids = model_inputs["input_ids"]

        attention_mask = model_inputs.get(
            "attention_mask"
        )

        if attention_mask is None:
            attention_mask = torch.ones_like(
                input_ids,
                dtype=torch.long,
            )

        # The base multimodal model returns hidden states.
        # It avoids allocating the vocabulary projection logits.
        grad_enabled = (
            not self.freeze_backbone
            and torch.is_grad_enabled()
        )

        with torch.set_grad_enabled(grad_enabled):
            outputs = self.model.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=model_inputs.get("pixel_values"),
                pixel_attention_mask=model_inputs.get(
                    "pixel_attention_mask"
                ),
                use_cache=self.use_cache,
                return_dict=True,
            )

        context = outputs.last_hidden_state

        visual_token_mask, text_token_mask = (
            self._make_token_masks(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        )

        return {
            "context": context,
            "attention_mask": attention_mask,
            "input_ids": input_ids,
            "visual_token_mask": visual_token_mask,
            "text_token_mask": text_token_mask,
        }

    @staticmethod
    def extract_visual_tokens(
        context: torch.Tensor,
        visual_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract visual token positions from multimodal context.

        Input:
            context: [B, L, D]
            visual_token_mask: [B, L]

        Output:
            visual_tokens: [B, N_max, D]
            visual_attention_mask: [B, N_max]

        Different samples may contain different numbers of valid
        visual tokens. The returned mask identifies valid positions.
        """

        if context.ndim != 3:
            raise ValueError(
                "context must have shape [B, L, D]."
            )

        if visual_token_mask.ndim != 2:
            raise ValueError(
                "visual_token_mask must have shape [B, L]."
            )

        if context.shape[:2] != visual_token_mask.shape:
            raise ValueError(
                "Context and visual token mask dimensions differ."
            )

        batch_size, _, hidden_size = context.shape

        counts = visual_token_mask.sum(dim=1)

        max_count = int(counts.max().item())

        if max_count == 0:
            raise ValueError(
                "No visual tokens were identified. "
                "Check the SmolVLM2 image_token_id and processor output."
            )

        visual_tokens = context.new_zeros(
            batch_size,
            max_count,
            hidden_size,
        )

        visual_attention_mask = torch.zeros(
            batch_size,
            max_count,
            dtype=torch.bool,
            device=context.device,
        )

        for batch_index in range(batch_size):
            selected = context[
                batch_index,
                visual_token_mask[batch_index],
            ]

            count = selected.shape[0]

            visual_tokens[
                batch_index,
                :count,
            ] = selected

            visual_attention_mask[
                batch_index,
                :count,
            ] = True

        return visual_tokens, visual_attention_mask

    @staticmethod
    def extract_text_tokens(
        context: torch.Tensor,
        text_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract non-image text positions from multimodal context.
        """

        if context.ndim != 3:
            raise ValueError(
                "context must have shape [B, L, D]."
            )

        if text_token_mask.shape != context.shape[:2]:
            raise ValueError(
                "Text token mask shape does not match context."
            )

        batch_size, _, hidden_size = context.shape

        counts = text_token_mask.sum(dim=1)

        max_count = int(counts.max().item())

        if max_count == 0:
            raise ValueError(
                "No text tokens were identified."
            )

        text_tokens = context.new_zeros(
            batch_size,
            max_count,
            hidden_size,
        )

        text_attention_mask = torch.zeros(
            batch_size,
            max_count,
            dtype=torch.bool,
            device=context.device,
        )

        for batch_index in range(batch_size):
            selected = context[
                batch_index,
                text_token_mask[batch_index],
            ]

            count = selected.shape[0]

            text_tokens[
                batch_index,
                :count,
            ] = selected

            text_attention_mask[
                batch_index,
                :count,
            ] = True

        return text_tokens, text_attention_mask

    def parameter_report(self) -> dict[str, int]:
        """
        Return parameter counts and backbone configuration.
        """

        total_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable_parameters = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "source_text_layers": self.source_depth,
            "active_text_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
        }

    def get_device(self) -> torch.device:
        return next(
            self.model.parameters()
        ).device


def build_smolvlm2_backbone(
    model_id: str = DEFAULT_MODEL_ID,
    num_hidden_layers: int = 16,
    dtype: str = "bfloat16",
    freeze: bool = True,
) -> SmolVLM2Backbone:
    """
    Convenience factory for Lite-Pi0.5.
    """

    return SmolVLM2Backbone(
        model_id=model_id,
        num_hidden_layers=num_hidden_layers,
        dtype=dtype,
        freeze=freeze,
    )
