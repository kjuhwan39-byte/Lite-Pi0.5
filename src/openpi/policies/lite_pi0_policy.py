
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch import Tensor

from openpi.models_pytorch.lite_pi0 import (
    LitePi0,
    LitePi0Config,
)
from openpi.models_pytorch.runtime_logger import RuntimeLogger


CAMERA_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


@dataclass
class LitePolicyConfig:
    checkpoint_path: str
    device: str = "cuda"
    flow_steps: int = 10
    action_execution_horizon: int = 8
    deterministic: bool = False
    seed: int = 42
    log_dir: str = "logs"
    experiment_id: str = "lite_pi05_inference"


class ActionNormalizer:
    """
    Normalize robot state and denormalize predicted actions.

    Statistics are expected to be computed from the training
    dataset using the same convention as the training pipeline.

    Supported mode:
        z-score normalization

    normalized = (value - mean) / std
    restored   = normalized * std + mean
    """

    def __init__(
        self,
        state_mean: Optional[np.ndarray] = None,
        state_std: Optional[np.ndarray] = None,
        action_mean: Optional[np.ndarray] = None,
        action_std: Optional[np.ndarray] = None,
        epsilon: float = 1e-6,
    ) -> None:
        self.state_mean = (
            None if state_mean is None
            else np.asarray(state_mean, dtype=np.float32)
        )
        self.state_std = (
            None if state_std is None
            else np.asarray(state_std, dtype=np.float32)
        )
        self.action_mean = (
            None if action_mean is None
            else np.asarray(action_mean, dtype=np.float32)
        )
        self.action_std = (
            None if action_std is None
            else np.asarray(action_std, dtype=np.float32)
        )
        self.epsilon = epsilon

    @classmethod
    def from_json(cls, path: str | Path) -> "ActionNormalizer":
        with Path(path).open("r", encoding="utf-8") as file:
            stats = json.load(file)

        required = (
            "state_mean",
            "state_std",
            "action_mean",
            "action_std",
        )

        missing = [
            key for key in required
            if key not in stats
        ]

        if missing:
            raise KeyError(
                f"Missing normalization statistics: {missing}"
            )

        return cls(
            state_mean=stats["state_mean"],
            state_std=stats["state_std"],
            action_mean=stats["action_mean"],
            action_std=stats["action_std"],
        )

    def normalize_state(
        self,
        state: np.ndarray,
    ) -> np.ndarray:
        if self.state_mean is None or self.state_std is None:
            raise RuntimeError(
                "State normalization statistics are missing."
            )

        return (
            (state - self.state_mean)
            / np.maximum(self.state_std, self.epsilon)
        )

    def denormalize_actions(
        self,
        actions: np.ndarray,
    ) -> np.ndarray:
        if self.action_mean is None or self.action_std is None:
            raise RuntimeError(
                "Action normalization statistics are missing."
            )

        return (
            actions * np.maximum(
                self.action_std,
                self.epsilon,
            )
            + self.action_mean
        )


class LitePi0Policy:
    """
    Inference wrapper for the experimental Lite-Pi0.5.

    Supports:
        - Checkpoint loading
        - Observation preparation
        - Action chunk generation
        - Receding-horizon action execution
        - CSV latency and memory logging

    Important:
        This wrapper does not automatically reproduce
        OpenPI's DROID normalization and action transforms.

        Real robot deployment requires the correct
        observation/action conventions and safety controls.
    """

    def __init__(
        self,
        config: LitePolicyConfig,
        normalizer: Optional[ActionNormalizer] = None,
        runtime_logger: Optional[RuntimeLogger] = None,
    ) -> None:
        self.config = config
        self.normalizer = normalizer

        requested_device = torch.device(config.device)

        if (
            requested_device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        self.device = requested_device

        if config.flow_steps <= 0:
            raise ValueError("flow_steps must be positive.")

        if config.action_execution_horizon <= 0:
            raise ValueError(
                "action_execution_horizon must be positive."
            )

        self._action_queue: deque[np.ndarray] = deque()
        self._inference_count = 0

        if runtime_logger is None:
            self.runtime_logger = RuntimeLogger(
                log_dir=config.log_dir,
                filename="inference_runtime.csv",
                experiment_id=config.experiment_id,
                device=self.device,
                flow_steps=config.flow_steps,
            )
            self._owns_logger = True
        else:
            self.runtime_logger = runtime_logger
            self._owns_logger = False

        checkpoint_path = Path(config.checkpoint_path)

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        with self.runtime_logger.measure(
            "setup",
            "checkpoint_read",
        ):
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )

        if "config" not in checkpoint or "model" not in checkpoint:
            raise KeyError(
                "Checkpoint must contain 'config' and 'model'."
            )

        model_config = LitePi0Config(
            **checkpoint["config"]
        )

        model_config.enable_runtime_logging = False

        with self.runtime_logger.measure(
            "setup",
            "model_initialization",
        ):
            self.model = LitePi0(
                config=model_config,
                runtime_logger=self.runtime_logger,
            )

            self.model.to(self.device)

        with self.runtime_logger.measure(
            "setup",
            "model_weights_loading",
        ):
            result = self.model.load_state_dict(
                checkpoint["model"],
                strict=False,
            )

            # Frozen VLM weights are intentionally absent
            # from training checkpoints.
            allowed_missing_prefix = "backbone.model."

            unexpected_missing = [
                key
                for key in result.missing_keys
                if not key.startswith(allowed_missing_prefix)
            ]

            if unexpected_missing:
                raise RuntimeError(
                    "Checkpoint is missing required parameters: "
                    f"{unexpected_missing[:20]}"
                )

            if result.unexpected_keys:
                raise RuntimeError(
                    "Checkpoint contains unexpected parameters: "
                    f"{result.unexpected_keys[:20]}"
                )

        self.model.eval()

        self.model_config = model_config

        if (
            config.action_execution_horizon
            > model_config.action_horizon
        ):
            raise ValueError(
                "action_execution_horizon cannot exceed "
                "the model's action_horizon."
            )

        self._noise_generator = torch.Generator(
            device=self.device
        )
        self._noise_generator.manual_seed(config.seed)

    @staticmethod
    def _prepare_image(value: Any) -> Tensor:
        """
        Convert one camera image into a CPU tensor.

        Input:
            HWC, CHW, PIL, NumPy or Torch

        Output:
            CHW tensor on CPU

        Pixel value scaling is delegated to the backbone.
        """
        if hasattr(value, "convert") and hasattr(value, "size"):
            value = np.asarray(value.convert("RGB"))

        image = torch.as_tensor(
            np.asarray(value)
            if not torch.is_tensor(value)
            else value.detach().cpu()
        )

        if image.ndim != 3:
            raise ValueError(
                f"Expected rank-3 image, got {tuple(image.shape)}"
            )

        if (
            image.shape[-1] in (1, 3, 4)
            and image.shape[0] not in (1, 3, 4)
        ):
            image = image.permute(2, 0, 1)

        if image.shape[0] not in (1, 3, 4):
            raise ValueError(
                "Expected CHW or HWC image with 1, 3, or 4 channels."
            )

        return image.contiguous()

    def prepare_observation(
        self,
        observation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """
        Convert a single raw observation into a batched
        LitePi0 observation.

        Expected:
            observation["image"][camera_name]
            observation["prompt"]
            observation["state"]

        If a normalizer is supplied, state is normalized.
        Otherwise state is assumed to be normalized already.
        """
        if "image" not in observation:
            raise KeyError("Observation is missing 'image'.")

        if "state" not in observation:
            raise KeyError("Observation is missing 'state'.")

        raw_images = observation["image"]
        raw_masks = observation.get("image_mask", {})

        if not isinstance(raw_images, Mapping):
            raise TypeError(
                "observation['image'] must be a mapping."
            )

        if raw_masks is None:
            raw_masks = {}

        images: dict[str, Tensor] = {}
        image_masks: dict[str, Tensor] = {}

        # Use a reference image for unavailable cameras.
        reference_image = None

        for key in CAMERA_KEYS:
            if key in raw_images:
                reference_image = self._prepare_image(
                    raw_images[key]
                )
                break

        if reference_image is None:
            raise ValueError(
                "No supported camera image was provided."
            )

        for key in CAMERA_KEYS:
            valid = (
                key in raw_images
                and bool(raw_masks.get(key, True))
            )

            if valid:
                image = self._prepare_image(
                    raw_images[key]
                )
            else:
                image = torch.zeros_like(reference_image)

            images[key] = image.unsqueeze(0)

            image_masks[key] = torch.tensor(
                [valid],
                dtype=torch.bool,
            )

        state = np.asarray(
            observation["state"],
            dtype=np.float32,
        )

        if state.ndim != 1:
            raise ValueError(
                "Single-observation state must be rank 1."
            )

        if self.normalizer is not None:
            state = self.normalizer.normalize_state(
                state
            )

        if state.shape[0] != self.model_config.state_dim:
            raise ValueError(
                f"Expected state_dim={self.model_config.state_dim}, "
                f"received {state.shape[0]}. "
                "Apply the correct OpenPI state padding transform."
            )

        prompt = str(observation.get("prompt", ""))

        return {
            "image": images,
            "image_mask": image_masks,
            "prompt": [prompt],
            "state": torch.from_numpy(
                np.array(state, copy=True)
            ).unsqueeze(0).to(self.device),
        }

    def _make_noise(self) -> Optional[Tensor]:
        """
        Generate reproducible Gaussian initial noise.

        If deterministic=False, the model generates
        random noise internally.
        """
        if not self.config.deterministic:
            return None

        return torch.randn(
            1,
            self.model_config.action_horizon,
            self.model_config.action_dim,
            generator=self._noise_generator,
            device=self.device,
            dtype=torch.float32,
        )

    @torch.inference_mode()
    def predict_action_chunk(
        self,
        observation: Mapping[str, Any],
    ) -> np.ndarray:
        """
        Predict a full action chunk from one observation.

        Returns:
            [action_horizon, action_dim]

        The result is in physical action units if a
        normalizer is supplied; otherwise it remains
        in normalized model units.
        """
        self._inference_count += 1
        inference_id = self._inference_count

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        start = time.perf_counter()

        with self.runtime_logger.measure(
            "inference",
            "policy_preprocessing",
            step=inference_id,
        ):
            prepared = self.prepare_observation(
                observation
            )

        noise = self._make_noise()

        with self.runtime_logger.measure(
            "inference",
            "model_action_generation",
            step=inference_id,
        ):
            actions = self.model.sample_actions(
                observation=prepared,
                noise=noise,
                num_steps=self.config.flow_steps,
            )

        with self.runtime_logger.measure(
            "inference",
            "policy_postprocessing",
            step=inference_id,
        ):
            result = actions[0].float().cpu().numpy()

            if self.normalizer is not None:
                result = (
                    self.normalizer.denormalize_actions(
                        result
                    )
                )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        elapsed = time.perf_counter() - start

        self.runtime_logger.log_inference(
            duration_sec=elapsed,
            step=inference_id,
        )

        return result

    def predict_action(
        self,
        observation: Mapping[str, Any],
    ) -> np.ndarray:
        """
        Return the next action.

        Generates a new chunk when the internal action
        queue is empty.

        This is a simple open-loop action chunk policy.
        """
        if not self._action_queue:
            chunk = self.predict_action_chunk(
                observation
            )

            execute_count = min(
                self.config.action_execution_horizon,
                len(chunk),
            )

            self._action_queue.extend(
                chunk[:execute_count]
            )

        return self._action_queue.popleft()

    def reset(self) -> None:
        """
        Clear queued actions when starting a new episode.
        """
        self._action_queue.clear()

    def parameter_report(self) -> dict[str, int]:
        return self.model.parameter_report()

    def close(self) -> None:
        if self._owns_logger:
            self.runtime_logger.close()

    def __enter__(self) -> "LitePi0Policy":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        if self._owns_logger:
            self.runtime_logger.close(
                status=(
                    "error"
                    if exc_type is not None
                    else "ok"
                )
            )


def load_lite_pi0_policy(
    checkpoint_path: str,
    device: str = "cuda",
    flow_steps: int = 10,
    action_execution_horizon: int = 8,
    normalization_stats_path: Optional[str] = None,
    experiment_id: str = "lite_pi05_inference",
) -> LitePi0Policy:
    """
    Convenience factory for LitePi0Policy.
    """
    normalizer = None

    if normalization_stats_path is not None:
        normalizer = ActionNormalizer.from_json(
            normalization_stats_path
        )

    config = LitePolicyConfig(
        checkpoint_path=checkpoint_path,
        device=device,
        flow_steps=flow_steps,
        action_execution_horizon=(
            action_execution_horizon
        ),
        experiment_id=experiment_id,
    )

    return LitePi0Policy(
        config=config,
        normalizer=normalizer,
    )
