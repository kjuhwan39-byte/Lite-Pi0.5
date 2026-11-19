
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

import openpi.models.gemma as _gemma



@dataclass
class LiteActionExpertOutput:
    velocity: Tensor
    loss: Optional[Tensor] = None
    noisy_actions: Optional[Tensor] = None
    timestep: Optional[Tensor] = None


def sinusoidal_time_embedding(
    timestep: Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> Tensor:
    """
    OpenPI-style sinusoidal timestep embedding.

    Args:
        timestep: [B], normally within [0, 1]
        dimension: even embedding dimension

    Returns:
        [B, dimension]
    """
    if timestep.ndim != 1:
        raise ValueError("timestep must have shape [B].")

    if dimension <= 0 or dimension % 2 != 0:
        raise ValueError(
            "Time embedding dimension must be positive and even."
        )

    fraction = torch.linspace(
        0.0,
        1.0,
        dimension // 2,
        device=timestep.device,
        dtype=torch.float32,
    )

    periods = min_period * (
        max_period / min_period
    ) ** fraction

    angles = (
        2.0
        * math.pi
        * timestep.float()[:, None]
        / periods[None, :]
    )

    return torch.cat(
        [torch.sin(angles), torch.cos(angles)],
        dim=-1,
    )


class ContextCrossAttention(nn.Module):
    """
    Cross-attention from action tokens to SmolVLM2 context.

    Query:
        Action tokens [B, H, D_expert]

    Key/Value:
        SmolVLM2 context [B, L, D_vlm]

    Supports precomputing K/V once per observation.
    """

    def __init__(
        self,
        expert_dim: int,
        context_dim: int,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if expert_dim % num_heads != 0:
            raise ValueError(
                "expert_dim must be divisible by num_heads."
            )

        self.expert_dim = expert_dim
        self.num_heads = num_heads
        self.head_dim = expert_dim // num_heads

        self.q_proj = nn.Linear(
            expert_dim,
            expert_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            context_dim,
            expert_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            context_dim,
            expert_dim,
            bias=False,
        )
        self.out_proj = nn.Linear(
            expert_dim,
            expert_dim,
            bias=False,
        )

        self.norm = nn.LayerNorm(expert_dim)
        self.dropout = dropout

        # Initially suppress the new residual branch.
        # This helps avoid a large perturbation at initialization.
        self.gate = nn.Parameter(torch.tensor(-4.0))

    def _split_heads(self, x: Tensor) -> Tensor:
        batch_size, sequence_length, _ = x.shape

        return x.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

    def prepare_context(
        self,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Precompute K/V for reuse during flow ODE steps.

        Returns:
            key: [B, heads, L, head_dim]
            value: [B, heads, L, head_dim]
            mask: [B, 1, 1, L] or None
        """
        if context.ndim != 3:
            raise ValueError(
                "context must have shape [B, L, D]."
            )

        if context.shape[-1] != self.k_proj.in_features:
            raise ValueError(
                "Unexpected context hidden dimension."
            )

        if context.shape[1] == 0:
            raise ValueError("Context cannot be empty.")

        key = self._split_heads(self.k_proj(context))
        value = self._split_heads(self.v_proj(context))

        attention_mask = None

        if context_mask is not None:
            if context_mask.shape != context.shape[:2]:
                raise ValueError(
                    "context_mask must have shape [B, L]."
                )

            valid = context_mask.to(
                device=context.device,
                dtype=torch.bool,
            )

            if not torch.all(valid.any(dim=-1)):
                raise ValueError(
                    "Each sample needs at least one valid context token."
                )

            attention_mask = valid[:, None, None, :]

        return key, value, attention_mask

    def forward(
        self,
        action_tokens: Tensor,
        prepared_context: tuple[
            Tensor,
            Tensor,
            Optional[Tensor],
        ],
    ) -> Tensor:
        key, value, mask = prepared_context

        residual = action_tokens
        query = self._split_heads(
            self.q_proj(self.norm(action_tokens))
        )

        query = query.to(dtype=key.dtype)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=False,
        )

        attended = attended.transpose(1, 2).contiguous()
        attended = attended.reshape(
            action_tokens.shape[0],
            action_tokens.shape[1],
            self.expert_dim,
        )

        attended = self.out_proj(attended)
        attended = attended.to(dtype=residual.dtype)

        return residual + torch.sigmoid(self.gate) * attended


class AdaRMSNorm(nn.Module):
    """OpenPI-style adaptive RMSNorm with zero-initialized scale/shift/gate."""

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.modulation = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, condition: Tensor) -> tuple[Tensor, Tensor]:
        variance = x.float().square().mean(dim=-1, keepdim=True)
        normalized = x.float() * torch.rsqrt(variance + self.eps)
        scale, shift, gate = self.modulation(condition).float().chunk(3, dim=-1)
        normalized = normalized * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return normalized.to(x.dtype), gate[:, None, :].to(x.dtype)


class GemmaExpertAttention(nn.Module):
    """Causal grouped-query self-attention with Gemma-style rotary embeddings."""

    def __init__(self, width: int, num_heads: int, num_kv_heads: int, head_dim: int) -> None:
        super().__init__()
        if num_heads % num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(width, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, width, bias=False)

    def _rope(self, x: Tensor) -> Tensor:
        # x: [B, heads, sequence, head_dim]. Matches OpenPI's split-half RoPE.
        length = x.shape[-2]
        half = self.head_dim // 2
        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        inv_freq = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        angles = positions[:, None] * inv_freq[None, :]
        sin = angles.sin()[None, None, :, :]
        cos = angles.cos()[None, None, :, :]
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, _ = x.shape
        q = self.q_proj(x).reshape(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self._rope(q)
        k = self._rope(k)
        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().reshape(batch, length, -1)
        return self.o_proj(attended)


class GemmaExpertBlock(nn.Module):
    """Gemma attention + GELU-gated FFN, each with adaptive RMSNorm."""

    def __init__(self, config) -> None:
        super().__init__()
        width = int(config.width)
        self.pre_attention_norm = AdaRMSNorm(width)
        self.attn = GemmaExpertAttention(
            width, int(config.num_heads), int(config.num_kv_heads), int(config.head_dim)
        )
        self.pre_ffw_norm = AdaRMSNorm(width)
        self.gate_proj = nn.Linear(width, int(config.mlp_dim), bias=False)
        self.up_proj = nn.Linear(width, int(config.mlp_dim), bias=False)
        self.down_proj = nn.Linear(int(config.mlp_dim), width, bias=False)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        normalized, gate = self.pre_attention_norm(x, condition)
        x = x + gate * self.attn(normalized)
        normalized, gate = self.pre_ffw_norm(x, condition)
        mlp = self.down_proj(F.gelu(self.gate_proj(normalized)) * self.up_proj(normalized))
        return x + gate * mlp


class GemmaActionTransformer(nn.Module):
    """Standalone PyTorch Gemma-shaped action expert; randomly initialized."""

    def __init__(self, config, gradient_checkpointing: bool = False) -> None:
        super().__init__()
        self.layers = nn.ModuleList([GemmaExpertBlock(config) for _ in range(int(config.depth))])
        self.final_norm = nn.RMSNorm(int(config.width), eps=1e-6)
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, inputs_embeds: Tensor, adarms_cond: Tensor) -> Tensor:
        x = inputs_embeds
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(layer, x, adarms_cond, use_reentrant=False)
            else:
                x = layer(x, adarms_cond)
        return self.final_norm(x)


class LiteActionExpert(nn.Module):
    """
    Lite-Pi0.5 Gemma Action Expert.

    Components:
        1. Action projection
        2. OpenPI-style timestep embedding
        3. AdaRMSNorm conditioning
        4. Cross-attention to SmolVLM2 context
        5. Gemma Action Expert
        6. Velocity projection
        7. Flow Matching training / ODE inference

    This is a research hybrid, not an exact reproduction
    of the original Pi0.5 joint-attention architecture.

    Uses a standalone PyTorch Gemma-shaped Transformer with AdaRMSNorm.
    Its weights are randomly initialized; it does not load a pretrained Gemma checkpoint.
    """

    def __init__(
        self,
        action_dim: int,
        action_horizon: int,
        context_dim: int = 960,
        expert_variant: str = "gemma_300m",
        cross_attention_heads: int = 8,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        if action_dim <= 0:
            raise ValueError("action_dim must be positive.")

        if action_horizon <= 0:
            raise ValueError(
                "action_horizon must be positive."
            )

        expert_config = _gemma.get_config(expert_variant)

        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.context_dim = context_dim

        self.expert_dim = int(expert_config.width)

        self.action_in_proj = nn.Linear(
            action_dim,
            self.expert_dim,
        )

        self.action_out_proj = nn.Linear(
            self.expert_dim,
            action_dim,
        )

        self.time_mlp_in = nn.Linear(
            self.expert_dim,
            self.expert_dim,
        )

        self.time_mlp_out = nn.Linear(
            self.expert_dim,
            self.expert_dim,
        )

        self.context_attention = ContextCrossAttention(
            expert_dim=self.expert_dim,
            context_dim=context_dim,
            num_heads=cross_attention_heads,
            dropout=dropout,
        )

        self.gemma_expert = GemmaActionTransformer(
            expert_config,
            gradient_checkpointing=use_gradient_checkpointing,
        )

    def _expert_dtype(self) -> torch.dtype:
        return next(
            self.gemma_expert.parameters()
        ).dtype

    def _validate_actions(self, actions: Tensor) -> None:
        if actions.ndim != 3:
            raise ValueError(
                "Actions must have shape [B, H, A]."
            )

        if actions.shape[1] != self.action_horizon:
            raise ValueError(
                f"Expected horizon {self.action_horizon}, "
                f"received {actions.shape[1]}."
            )

        if actions.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected action_dim {self.action_dim}, "
                f"received {actions.shape[2]}."
            )

    def prepare_context(
        self,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Compute context K/V once for a full ODE rollout.
        """
        dtype = self.context_attention.k_proj.weight.dtype

        return self.context_attention.prepare_context(
            context.to(dtype=dtype),
            context_mask,
        )

    def embed_actions(
        self,
        noisy_actions: Tensor,
        timestep: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Create action embeddings and AdaRMSNorm conditioning.
        """
        self._validate_actions(noisy_actions)

        if timestep.shape != (noisy_actions.shape[0],):
            raise ValueError(
                "timestep must have shape [B]."
            )

        action_dtype = self.action_in_proj.weight.dtype

        action_emb = self.action_in_proj(
            noisy_actions.to(dtype=action_dtype)
        )

        time_emb = sinusoidal_time_embedding(
            timestep=timestep,
            dimension=self.expert_dim,
        )

        time_emb = time_emb.to(dtype=action_dtype)

        condition = self.time_mlp_in(time_emb)
        condition = F.silu(condition)
        condition = self.time_mlp_out(condition)
        condition = F.silu(condition)

        return action_emb, condition

    def predict_velocity(
        self,
        noisy_actions: Tensor,
        timestep: Tensor,
        prepared_context: tuple[
            Tensor,
            Tensor,
            Optional[Tensor],
        ],
    ) -> Tensor:
        """
        Predict the flow-matching velocity field.

        Args:
            noisy_actions: [B, H, A]
            timestep: [B]
            prepared_context: cached cross-attention K/V

        Returns:
            velocity: [B, H, A]
        """
        action_emb, condition = self.embed_actions(
            noisy_actions,
            timestep,
        )

        # Cross-attention conditioning.
        action_emb = self.context_attention(
            action_emb,
            prepared_context,
        )

        expert_dtype = self._expert_dtype()

        action_emb = action_emb.to(dtype=expert_dtype)
        condition = condition.to(dtype=expert_dtype)

        hidden_states = self.gemma_expert(
            inputs_embeds=action_emb,
            adarms_cond=condition,
        )

        hidden_states = hidden_states.to(
            dtype=self.action_out_proj.weight.dtype
        )

        velocity = self.action_out_proj(hidden_states)

        return velocity.float()

    def forward(
        self,
        actions: Tensor,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
        noise: Optional[Tensor] = None,
        timestep: Optional[Tensor] = None,
    ) -> LiteActionExpertOutput:
        """
        Flow Matching training forward.

        OpenPI convention:
            x_t = t * noise + (1 - t) * actions
            target_velocity = noise - actions

        Returns per-element MSE loss, matching OpenPI's
        unreduced training loss convention.
        """
        self._validate_actions(actions)

        batch_size = actions.shape[0]

        if context.shape[0] != batch_size:
            raise ValueError(
                "Context and actions batch sizes differ."
            )

        if noise is None:
            noise = torch.randn_like(actions)
        elif noise.shape != actions.shape:
            raise ValueError(
                "Noise must have the same shape as actions."
            )

        if timestep is None:
            timestep = torch.rand(
                batch_size,
                device=actions.device,
                dtype=torch.float32,
            )

        if timestep.shape != (batch_size,):
            raise ValueError(
                "timestep must have shape [B]."
            )

        t = timestep.float()[:, None, None]

        x_t = (
            t * noise.float()
            + (1.0 - t) * actions.float()
        )

        target_velocity = noise.float() - actions.float()

        prepared_context = self.prepare_context(
            context,
            context_mask,
        )

        predicted_velocity = self.predict_velocity(
            noisy_actions=x_t,
            timestep=timestep,
            prepared_context=prepared_context,
        )

        loss = F.mse_loss(
            predicted_velocity,
            target_velocity,
            reduction="none",
        )

        return LiteActionExpertOutput(
            velocity=predicted_velocity,
            loss=loss,
            noisy_actions=x_t,
            timestep=timestep,
        )

    @torch.no_grad()
    def sample_actions(
        self,
        context: Tensor,
        context_mask: Optional[Tensor] = None,
        noise: Optional[Tensor] = None,
        num_steps: int = 10,
    ) -> Tensor:
        """
        Euler integration of the learned flow.

        Starts from Gaussian noise at t=1 and integrates
        toward t=0.

        Context K/V is calculated once and reused across
        all ODE steps.

        Returns:
            [B, action_horizon, action_dim]
        """
        if num_steps <= 0:
            raise ValueError(
                "num_steps must be positive."
            )

        if context.ndim != 3:
            raise ValueError(
                "context must have shape [B, L, D]."
            )

        batch_size = context.shape[0]

        if noise is None:
            x_t = torch.randn(
                batch_size,
                self.action_horizon,
                self.action_dim,
                device=context.device,
                dtype=torch.float32,
            )
        else:
            self._validate_actions(noise)
            x_t = noise.float()

        prepared_context = self.prepare_context(
            context,
            context_mask,
        )

        dt = -1.0 / float(num_steps)

        for step in range(num_steps):
            t_value = 1.0 - step / float(num_steps)

            timestep = torch.full(
                (batch_size,),
                t_value,
                device=context.device,
                dtype=torch.float32,
            )

            velocity = self.predict_velocity(
                noisy_actions=x_t,
                timestep=timestep,
                prepared_context=prepared_context,
            )

            x_t = x_t + dt * velocity

        return x_t

    def parameter_report(self) -> dict[str, int]:
        """
        Count parameters by module.
        """
        expert_params = sum(
            p.numel() for p in self.gemma_expert.parameters()
        )

        attention_params = sum(
            p.numel()
            for p in self.context_attention.parameters()
        )

        total_params = sum(
            p.numel() for p in self.parameters()
        )

        trainable_params = sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

        return {
            "gemma_expert_parameters": expert_params,
            "cross_attention_parameters": attention_params,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
        }


def build_lite_action_expert(
    action_dim: int,
    action_horizon: int,
    context_dim: int = 960,
    expert_variant: str = "gemma_300m",
) -> LiteActionExpert:
    """
    Factory for the Lite-Pi0.5 action expert.
    """
    return LiteActionExpert(
        action_dim=action_dim,
        action_horizon=action_horizon,
        context_dim=context_dim,
        expert_variant=expert_variant,
    )
