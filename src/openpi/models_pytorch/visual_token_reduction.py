
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class TokenReductionOutput:
    """Result returned by VisualTokenReducer."""

    tokens: torch.Tensor
    indices: torch.Tensor
    scores: Optional[torch.Tensor] = None


class VisualTokenReducer(nn.Module):
    """
    Reduces the number of visual tokens.

    Supported input:
        [B, N, D]
        [B, T, N, D]
        [..., N, D]

    Args:
        hidden_size:
            Dimension of each visual token.

        num_tokens:
            Target number of visual tokens.
            Example: 256 -> 128 or 64.

        strategy:
            "uniform":
                Selects tokens evenly across the original sequence.

            "learned":
                Uses a trainable scoring layer and selects the
                highest-scoring tokens.

        sort_indices:
            Sort selected indices into their original sequence order.
            This is useful for preserving approximate spatial ordering.

    Important:
        This module must receive visual tokens only.
        Do not pass concatenated language and visual tokens unless
        you explicitly want to reduce both.
    """

    def __init__(
        self,
        hidden_size: int,
        num_tokens: int,
        strategy: str = "uniform",
        sort_indices: bool = True,
    ) -> None:
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")

        if num_tokens <= 0:
            raise ValueError("num_tokens must be positive.")

        if strategy not in {"uniform", "learned"}:
            raise ValueError(
                "strategy must be either 'uniform' or 'learned'."
            )

        self.hidden_size = hidden_size
        self.num_tokens = num_tokens
        self.strategy = strategy
        self.sort_indices = sort_indices

        if strategy == "learned":
            self.scorer = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.Linear(hidden_size, 1, bias=True),
            )
        else:
            self.scorer = None

    def _validate_input(
        self,
        tokens: torch.Tensor,
    ) -> None:
        if not isinstance(tokens, torch.Tensor):
            raise TypeError("tokens must be a torch.Tensor.")

        if tokens.ndim < 3:
            raise ValueError(
                "Expected tokens with shape [..., N, D]."
            )

        if tokens.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden size {self.hidden_size}, "
                f"but received {tokens.shape[-1]}."
            )

        if tokens.shape[-2] <= 0:
            raise ValueError("Input must contain at least one token.")

    def _flatten_tokens(
        self,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, ...]]:
        """
        Converts [..., N, D] into [B_flat, N, D].
        """
        leading_shape = tuple(tokens.shape[:-2])

        flattened = tokens.reshape(
            -1,
            tokens.shape[-2],
            tokens.shape[-1],
        )

        return flattened, leading_shape

    def _flatten_mask(
        self,
        token_mask: Optional[torch.Tensor],
        leading_shape: tuple[int, ...],
        batch_size: int,
        num_input_tokens: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if token_mask is None:
            return None

        if not isinstance(token_mask, torch.Tensor):
            raise TypeError("token_mask must be a torch.Tensor.")

        expected_shape = (*leading_shape, num_input_tokens)

        if tuple(token_mask.shape) != expected_shape:
            raise ValueError(
                f"Expected token_mask shape {expected_shape}, "
                f"but received {tuple(token_mask.shape)}."
            )

        mask = token_mask.to(
            device=device,
            dtype=torch.bool,
        )

        return mask.reshape(batch_size, num_input_tokens)

    def _uniform_indices(
        self,
        batch_size: int,
        num_input_tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Selects evenly distributed token indices.
        """
        indices = torch.linspace(
            0,
            num_input_tokens - 1,
            steps=self.num_tokens,
            device=device,
        )

        indices = indices.round().long()

        return indices.unsqueeze(0).expand(
            batch_size,
            -1,
        )

    def _learned_indices(
        self,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Selects tokens according to learned importance scores.

        Returns:
            indices: [B, K]
            selected_scores: [B, K]
        """
        scores = self.scorer(tokens).squeeze(-1)

        if token_mask is not None:
            valid_counts = token_mask.sum(dim=-1)

            if torch.any(valid_counts < self.num_tokens):
                raise ValueError(
                    "Every sample must contain at least "
                    f"{self.num_tokens} valid tokens."
                )

            scores = scores.masked_fill(
                ~token_mask,
                float("-inf"),
            )

        selected_scores, indices = torch.topk(
            scores,
            k=self.num_tokens,
            dim=-1,
            largest=True,
            sorted=False,
        )

        if self.sort_indices:
            order = torch.argsort(indices, dim=-1)

            indices = torch.gather(
                indices,
                dim=-1,
                index=order,
            )

            selected_scores = torch.gather(
                selected_scores,
                dim=-1,
                index=order,
            )

        return indices, selected_scores

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        return_info: bool = False,
    ) -> torch.Tensor | TokenReductionOutput:
        """
        Args:
            tokens:
                Visual features with shape [..., N, D].

            token_mask:
                Optional boolean mask with shape [..., N].
                True means valid token.
                False means padding or invalid token.

            return_info:
                If True, returns TokenReductionOutput.
                Otherwise, returns only reduced tokens.

        Returns:
            Reduced visual tokens with shape [..., K, D].

            If return_info=True:
                TokenReductionOutput containing tokens,
                original indices, and optional importance scores.
        """
        self._validate_input(tokens)

        flattened, leading_shape = self._flatten_tokens(tokens)

        batch_size, num_input_tokens, hidden_size = flattened.shape

        flat_mask = self._flatten_mask(
            token_mask=token_mask,
            leading_shape=leading_shape,
            batch_size=batch_size,
            num_input_tokens=num_input_tokens,
            device=tokens.device,
        )

        # No reduction is required.
        if num_input_tokens <= self.num_tokens:
            indices = torch.arange(
                num_input_tokens,
                device=tokens.device,
            )

            indices = indices.unsqueeze(0).expand(
                batch_size,
                -1,
            )

            reduced = flattened

            selected_scores = None

        elif self.strategy == "uniform":
            indices = self._uniform_indices(
                batch_size=batch_size,
                num_input_tokens=num_input_tokens,
                device=tokens.device,
            )

            selected_scores = None

            if flat_mask is not None:
                selected_valid = torch.gather(
                    flat_mask,
                    dim=1,
                    index=indices,
                )

                if not torch.all(selected_valid):
                    raise ValueError(
                        "Uniform reduction selected an invalid token. "
                        "Use learned reduction or provide a mask with "
                        "valid tokens at the selected positions."
                    )

        else:
            indices, selected_scores = self._learned_indices(
                tokens=flattened,
                token_mask=flat_mask,
            )

        gather_indices = indices.unsqueeze(-1).expand(
            -1,
            -1,
            hidden_size,
        )

        if num_input_tokens > self.num_tokens:
            reduced = torch.gather(
                flattened,
                dim=1,
                index=gather_indices,
            )

        output_shape = (
            *leading_shape,
            reduced.shape[-2],
            hidden_size,
        )

        reduced = reduced.reshape(output_shape)

        if not return_info:
            return reduced

        index_shape = (
            *leading_shape,
            indices.shape[-1],
        )

        indices = indices.reshape(index_shape)

        if selected_scores is not None:
            selected_scores = selected_scores.reshape(index_shape)

        return TokenReductionOutput(
            tokens=reduced,
            indices=indices,
            scores=selected_scores,
        )


def build_visual_token_reducer(
    hidden_size: int,
    target_tokens: int = 64,
    strategy: str = "uniform",
) -> VisualTokenReducer:
    """
    Convenience factory for Lite-Pi0.5 experiments.
    """
    return VisualTokenReducer(
        hidden_size=hidden_size,
        num_tokens=target_tokens,
        strategy=strategy,
        sort_indices=True,
    )


if __name__ == "__main__":
    # Standalone shape test.
    # This does not require loading SmolVLM2 or OpenPI.

    batch_size = 2
    input_tokens = 256
    hidden_size = 960

    visual_features = torch.randn(
        batch_size,
        input_tokens,
        hidden_size,
    )

    reducer_128 = build_visual_token_reducer(
        hidden_size=hidden_size,
        target_tokens=128,
        strategy="uniform",
    )

    reducer_64 = build_visual_token_reducer(
        hidden_size=hidden_size,
        target_tokens=64,
        strategy="uniform",
    )

    output_128 = reducer_128(visual_features)
    output_64 = reducer_64(visual_features)

    print("Input shape:", tuple(visual_features.shape))
    print("128-token output:", tuple(output_128.shape))
    print("64-token output:", tuple(output_64.shape))

    # Learned selection example.
    learned_reducer = build_visual_token_reducer(
        hidden_size=hidden_size,
        target_tokens=64,
        strategy="learned",
    )

    learned_output = learned_reducer(
        visual_features,
        return_info=True,
    )

    print(
        "Learned output:",
        tuple(learned_output.tokens.shape),
    )
    print(
        "Selected indices:",
        tuple(learned_output.indices.shape),
    )
