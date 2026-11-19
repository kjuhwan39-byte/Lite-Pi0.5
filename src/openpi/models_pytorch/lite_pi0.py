
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
from torch import Tensor, nn

from openpi.models_pytorch.smolvlm2_backbone import (
    DEFAULT_MODEL_ID,
    SmolVLM2Backbone,
)
from openpi.models_pytorch.visual_token_reduction import (
    VisualTokenReducer,
)
from openpi.models_pytorch.lite_action_expert import (
    LiteActionExpert,
)
from openpi.models_pytorch.runtime_logger import RuntimeLogger


@dataclass
class LitePi0Config:
    """
    Research configuration for Lite-Pi0.5.

    action_dim and state_dim must match the data transforms
    and normalization used by the training pipeline.
    """

    model_id: str = DEFAULT_MODEL_ID

    num_hidden_layers: int = 16
    visual_tokens: int = 64
    token_strategy: str = "uniform"

    # OpenPI-compatible padded dimensions by default.
    # These must be checked against the DROID config.
    action_dim: int = 32
    state_dim: int = 32
    action_horizon: int = 50

    context_dim: int = 960
    expert_variant: str = "gemma_300m"
    cross_attention_heads: int = 8

    vlm_dtype: str = "bfloat16"
    freeze_vlm: bool = True

    # Preserve original SmolVLM2 image processing by default.
    image_splitting: bool = True

    flow_steps: int = 10
    gradient_checkpointing: bool = False

    # Include the instruction tokens alongside selected
    # visual tokens and the embedded robot state.
    include_text_tokens: bool = True

    # If None, all available text tokens are retained.
    max_text_tokens: Optional[int] = 128

    # True: preserve full multimodal VLM context.
    # False: select visual and text tokens separately.
    #
    # False is the experimental lightweight setting.
    preserve_full_context: bool = False

    # A fixed cap on selected visual tokens for the entire
    # observation, not independently for each camera.
    #
    # Per-camera reduction requires an additional mapping
    # from image placeholders to their source camera.
    log_dir: str = "logs"
    experiment_id: str = "lite_pi05"
    enable_runtime_logging: bool = True


@dataclass
class LitePi0Output:
    loss: Tensor
    velocity: Tensor
    loss_per_element: Tensor
    context_length: int


class LitePi0(nn.Module):
    """
    Experimental Lite-Pi0.5 model.

    Inputs:
        observation:
            {
                "image": {
                    "base_0_rgb": ...,
                    "left_wrist_0_rgb": ...,
                    "right_wrist_0_rgb": ...
                },
                "image_mask": {...},
                "prompt": list[str] | str,
                "state": Tensor[B, state_dim],
            }

        actions:
            Tensor[B, action_horizon, action_dim]

    Training:
        observation -> SmolVLM2
                    -> token reduction
                    -> state conditioning
                    -> Gemma action expert
                    -> flow matching loss

    Inference:
        observation -> encoded context
                    -> flow ODE sampling
                    -> action chunk

    This architecture is a research hybrid.
    It is not an exact implementation of the original
    Pi0.5 joint-attention architecture.
    """

    def __init__(
        self,
        config: Optional[LitePi0Config] = None,
        runtime_logger: Optional[RuntimeLogger] = None,
    ) -> None:
        super().__init__()

        self.config = config or LitePi0Config()

        if self.config.visual_tokens <= 0:
            raise ValueError("visual_tokens must be positive.")

        if self.config.state_dim <= 0:
            raise ValueError("state_dim must be positive.")

        if self.config.flow_steps <= 0:
            raise ValueError("flow_steps must be positive.")

        self.backbone = SmolVLM2Backbone(
            model_id=self.config.model_id,
            num_hidden_layers=self.config.num_hidden_layers,
            dtype=self.config.vlm_dtype,
            freeze=self.config.freeze_vlm,
        )

        # Configure image splitting without changing model weights.
        self.backbone.processor.image_processor.do_image_splitting = (
            self.config.image_splitting
        )

        actual_context_dim = self.backbone.hidden_size

        if actual_context_dim != self.config.context_dim:
            raise ValueError(
                "SmolVLM2 hidden size does not match config: "
                f"{actual_context_dim} != "
                f"{self.config.context_dim}"
            )

        self.visual_reducer = VisualTokenReducer(
            hidden_size=actual_context_dim,
            num_tokens=self.config.visual_tokens,
            strategy=self.config.token_strategy,
        )

        # Embed robot proprioception into the same context
        # dimension used by the visual-language backbone.
        self.state_projection = nn.Sequential(
            nn.LayerNorm(self.config.state_dim),
            nn.Linear(
                self.config.state_dim,
                actual_context_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                actual_context_dim,
                actual_context_dim,
            ),
        )

        self.action_expert = LiteActionExpert(
            action_dim=self.config.action_dim,
            action_horizon=self.config.action_horizon,
            context_dim=actual_context_dim,
            expert_variant=self.config.expert_variant,
            cross_attention_heads=(
                self.config.cross_attention_heads
            ),
            use_gradient_checkpointing=(
                self.config.gradient_checkpointing
            ),
        )

        if runtime_logger is not None:
            self.runtime_logger = runtime_logger
            self._owns_logger = False

        elif self.config.enable_runtime_logging:
            self.runtime_logger = RuntimeLogger(
                log_dir=self.config.log_dir,
                filename="runtime_log.csv",
                experiment_id=self.config.experiment_id,
                layer_count=self.config.num_hidden_layers,
                visual_token_count=self.config.visual_tokens,
                flow_steps=self.config.flow_steps,
            )
            self._owns_logger = True

        else:
            self.runtime_logger = None
            self._owns_logger = False

    def _measure(self, phase: str, event: str):
        """
        Return either the CSV logger's measurement context
        or a no-op context when logging is disabled.
        """
        from contextlib import nullcontext

        if self.runtime_logger is None:
            return nullcontext()

        return self.runtime_logger.measure(
            phase=phase,
            event=event,
        )

    def _model_device(self) -> torch.device:
        return next(self.parameters()).device

    def _validate_state(
        self,
        state: Tensor,
        batch_size: int,
    ) -> Tensor:
        if not torch.is_tensor(state):
            state = torch.as_tensor(state)

        if state.ndim == 1 and batch_size == 1:
            state = state.unsqueeze(0)

        expected = (batch_size, self.config.state_dim)

        if tuple(state.shape) != expected:
            raise ValueError(
                f"Expected state shape {expected}, "
                f"received {tuple(state.shape)}."
            )

        return state

    def _get_state(
        self,
        observation: Mapping[str, Any],
        batch_size: int,
    ) -> Tensor:
        if "state" not in observation:
            raise KeyError(
                "Observation is missing 'state'. "
                "The DROID preprocessing pipeline must "
                "provide normalized, padded robot state."
            )

        return self._validate_state(
            observation["state"],
            batch_size,
        )

    @staticmethod
    def _pack_masked_tokens(
        tokens: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Pack variable-length valid tokens into padded batches.

        The packing operation uses gather so gradients still
        propagate to the selected token representations.

        Args:
            tokens: [B, L, D]
            mask: [B, L], True for valid tokens

        Returns:
            packed: [B, max_valid_count, D]
            packed_mask: [B, max_valid_count]
        """
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [B, L, D].")

        if mask.shape != tokens.shape[:2]:
            raise ValueError("mask shape does not match tokens.")

        mask = mask.bool()

        counts = mask.sum(dim=1)

        if torch.any(counts == 0):
            raise ValueError(
                "Every sample needs at least one valid token."
            )

        batch_size, sequence_length, hidden_size = tokens.shape
        max_count = int(counts.max().item())

        positions = torch.arange(
            sequence_length,
            device=tokens.device,
        ).unsqueeze(0).expand(batch_size, -1)

        # Valid positions appear first, preserving their order.
        sort_keys = torch.where(
            mask,
            positions,
            positions + sequence_length,
        )

        indices = torch.argsort(
            sort_keys,
            dim=1,
            stable=True,
        )[:, :max_count]

        packed = torch.gather(
            tokens,
            dim=1,
            index=indices.unsqueeze(-1).expand(
                -1, -1, hidden_size
            ),
        )

        packed_mask = (
            torch.arange(
                max_count,
                device=tokens.device,
            )[None, :] < counts[:, None]
        )

        packed = packed * packed_mask.unsqueeze(-1)

        return packed, packed_mask

    def _reduce_visual_tokens(
        self,
        tokens: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Reduce visual tokens while preserving valid masks.

        For uniform selection, indices are distributed over
        each sample's valid tokens rather than padding.

        For learned selection, the scorer chooses valid
        tokens with the highest scores.
        """
        if tokens.ndim != 3:
            raise ValueError("Expected [B, N, D] tokens.")

        mask = mask.bool()
        counts = mask.sum(dim=1)

        if torch.any(counts == 0):
            raise ValueError(
                "Each sample must contain visual tokens."
            )

        batch_size, sequence_length, hidden_size = tokens.shape

        # Fixed output length, but never longer than the
        # longest available visual sequence.
        target = min(
            self.config.visual_tokens,
            sequence_length,
        )

        if self.config.token_strategy == "learned":
            if torch.any(counts < target):
                # Use the common valid length to avoid
                # selecting padded tokens.
                target = int(counts.min().item())

            if target == self.visual_reducer.num_tokens:
                output = self.visual_reducer(
                    tokens,
                    token_mask=mask,
                    return_info=True,
                )
                reduced = output.tokens
                reduced_mask = torch.ones(
                    batch_size,
                    reduced.shape[1],
                    device=tokens.device,
                    dtype=torch.bool,
                )
                return reduced, reduced_mask

            # Support variable token counts without creating
            # a new scorer module or new trainable parameters.
            scores = self.visual_reducer.scorer(
                tokens
            ).squeeze(-1)

            scores = scores.masked_fill(
                ~mask,
                float("-inf"),
            )

            indices = scores.topk(
                k=target,
                dim=1,
                sorted=False,
            ).indices

            indices = indices.sort(dim=1).values

            reduced = torch.gather(
                tokens,
                1,
                indices.unsqueeze(-1).expand(
                    -1, -1, hidden_size
                ),
            )

            reduced_mask = torch.ones(
                batch_size,
                target,
                device=tokens.device,
                dtype=torch.bool,
            )

            return reduced, reduced_mask

        # Uniformly sample each sample's valid token range.
        fractions = torch.linspace(
            0.0,
            1.0,
            target,
            device=tokens.device,
        )

        indices = torch.round(
            fractions[None, :]
            * (counts[:, None] - 1)
        ).long()

        reduced = torch.gather(
            tokens,
            dim=1,
            index=indices.unsqueeze(-1).expand(
                -1, -1, hidden_size
            ),
        )

        # When a sample contains fewer than target tokens,
        # rounded indices can repeat. Keep only the first
        # occurrence of each selected position.
        reduced_mask = torch.ones(
            batch_size,
            target,
            device=tokens.device,
            dtype=torch.bool,
        )

        if target > 1:
            reduced_mask[:, 1:] = (
                indices[:, 1:] != indices[:, :-1]
            )

        return reduced, reduced_mask

    def _encode_context(
        self,
        observation: Mapping[str, Any],
    ) -> tuple[Tensor, Tensor]:
        """
        Encode images, language, and robot state into a
        single masked context for cross-attention.
        """
        with self._measure("inference", "preprocessing_and_vlm"):
            backbone_output = self.backbone(observation)

        context = backbone_output["context"]
        attention_mask = backbone_output[
            "attention_mask"
        ].bool()

        batch_size = context.shape[0]

        with self._measure("inference", "context_preparation"):
            if self.config.preserve_full_context:
                selected_context = context
                selected_mask = attention_mask

            else:
                visual_mask = backbone_output[
                    "visual_token_mask"
                ].bool()

                text_mask = backbone_output[
                    "text_token_mask"
                ].bool()

                visual_tokens, visual_valid = (
                    self._pack_masked_tokens(
                        context,
                        visual_mask,
                    )
                )

                visual_tokens, visual_valid = (
                    self._reduce_visual_tokens(
                        visual_tokens,
                        visual_valid,
                    )
                )

                parts = [visual_tokens]
                masks = [visual_valid]

                if self.config.include_text_tokens:
                    text_tokens, text_valid = (
                        self._pack_masked_tokens(
                            context,
                            text_mask,
                        )
                    )

                    max_text = self.config.max_text_tokens

                    if max_text is not None:
                        if max_text <= 0:
                            raise ValueError(
                                "max_text_tokens must be positive."
                            )

                        text_tokens = text_tokens[
                            :, :max_text
                        ]
                        text_valid = text_valid[
                            :, :max_text
                        ]

                    parts.append(text_tokens)
                    masks.append(text_valid)

                selected_context = torch.cat(
                    parts,
                    dim=1,
                )

                selected_mask = torch.cat(
                    masks,
                    dim=1,
                )

            state = self._get_state(
                observation,
                batch_size,
            )

            state_dtype = (
                self.state_projection[1].weight.dtype
            )

            state = state.to(
                device=context.device,
                dtype=state_dtype,
            )

            state_token = self.state_projection(
                state
            ).unsqueeze(1)

            # All context parts must share the same dtype.
            state_token = state_token.to(
                dtype=selected_context.dtype
            )

            state_mask = torch.ones(
                batch_size,
                1,
                dtype=torch.bool,
                device=context.device,
            )

            selected_context = torch.cat(
                [selected_context, state_token],
                dim=1,
            )

            selected_mask = torch.cat(
                [selected_mask, state_mask],
                dim=1,
            )

        return selected_context, selected_mask

    def encode_observation(
        self,
        observation: Mapping[str, Any],
    ) -> tuple[Tensor, Tensor]:
        """
        Public API for encoding a robot observation.

        Returns:
            context: [B, L, D]
            context_mask: [B, L]
        """
        return self._encode_context(observation)

    def forward(
        self,
        observation: Mapping[str, Any],
        actions: Tensor,
        action_mask: Optional[Tensor] = None,
        noise: Optional[Tensor] = None,
        timestep: Optional[Tensor] = None,
    ) -> LitePi0Output:
        """
        Compute the flow-matching training loss.

        Args:
            observation:
                Batched DROID observation.

            actions:
                Normalized action chunks [B, H, A].

            action_mask:
                Optional mask of shape [B, H, A].
                True means the loss element is valid.

            noise:
                Optional fixed Gaussian noise for
                reproducible training or distillation.

            timestep:
                Optional fixed timestep [B].

        Returns:
            LitePi0Output with scalar mean loss.
        """
        if not torch.is_tensor(actions):
            actions = torch.as_tensor(actions)

        if actions.ndim != 3:
            raise ValueError(
                "actions must have shape [B, H, A]."
            )

        expected_tail = (
            self.config.action_horizon,
            self.config.action_dim,
        )

        if tuple(actions.shape[1:]) != expected_tail:
            raise ValueError(
                f"Expected actions [B, {expected_tail[0]}, "
                f"{expected_tail[1]}], got "
                f"{tuple(actions.shape)}."
            )

        with self._measure("training", "context_encoding"):
            context, context_mask = (
                self._encode_context(observation)
            )

        actions = actions.to(
            device=context.device,
            dtype=torch.float32,
        )

        if noise is not None:
            noise = noise.to(
                device=context.device,
                dtype=torch.float32,
            )

        if timestep is not None:
            timestep = timestep.to(
                device=context.device,
                dtype=torch.float32,
            )

        with self._measure("training", "flow_matching_forward"):
            expert_output = self.action_expert(
                actions=actions,
                context=context,
                context_mask=context_mask,
                noise=noise,
                timestep=timestep,
            )

        element_loss = expert_output.loss

        if element_loss is None:
            raise RuntimeError(
                "Action Expert did not return a loss."
            )

        if action_mask is not None:
            if not torch.is_tensor(action_mask):
                action_mask = torch.as_tensor(action_mask)

            if action_mask.shape != element_loss.shape:
                raise ValueError(
                    "action_mask must match actions shape."
                )

            valid = action_mask.to(
                device=element_loss.device,
                dtype=element_loss.dtype,
            )

            denominator = valid.sum().clamp(min=1.0)

            loss = (
                (element_loss * valid).sum()
                / denominator
            )

        else:
            loss = element_loss.mean()

        return LitePi0Output(
            loss=loss,
            velocity=expert_output.velocity,
            loss_per_element=element_loss,
            context_length=context.shape[1],
        )

    @torch.no_grad()
    def sample_actions(
        self,
        observation: Mapping[str, Any],
        noise: Optional[Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> Tensor:
        """
        Generate a normalized action chunk.

        The caller is responsible for converting the
        normalized actions back to robot action units.
        """
        if num_steps is None:
            num_steps = self.config.flow_steps

        with self._measure(
            "inference",
            "observation_encoding",
        ):
            context, context_mask = (
                self._encode_context(observation)
            )

        if noise is not None:
            noise = noise.to(
                device=context.device,
                dtype=torch.float32,
            )

        with self._measure(
            "inference",
            "action_sampling_ode",
        ):
            actions = self.action_expert.sample_actions(
                context=context,
                context_mask=context_mask,
                noise=noise,
                num_steps=num_steps,
            )

        return actions

    def parameter_report(self) -> dict[str, int]:
        """
        Return model parameter counts.
        """
        total = sum(
            parameter.numel()
            for parameter in self.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "backbone_parameters": sum(
                p.numel()
                for p in self.backbone.parameters()
            ),
            "action_expert_parameters": sum(
                p.numel()
                for p in self.action_expert.parameters()
            ),
            "visual_reducer_parameters": sum(
                p.numel()
                for p in self.visual_reducer.parameters()
            ),
            "state_projection_parameters": sum(
                p.numel()
                for p in self.state_projection.parameters()
            ),
        }

    def close_logger(self, status: str = "ok") -> None:
        """
        Close the internally created CSV logger.

        When a logger was provided by the caller, its
        lifecycle remains the caller's responsibility.
        """
        if (
            self.runtime_logger is not None
            and self._owns_logger
        ):
            self.runtime_logger.close(status=status)


def build_lite_pi0(
    config: Optional[LitePi0Config] = None,
    runtime_logger: Optional[RuntimeLogger] = None,
) -> LitePi0:
    """
    Factory for the experimental Lite-Pi0.5 policy.
    """
    return LitePi0(
        config=config,
        runtime_logger=runtime_logger,
    )
