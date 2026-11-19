import torch

from openpi.models_pytorch.visual_token_reduction import (
    VisualTokenReducer,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    batch_size = 2
    input_tokens = 512
    hidden_size = 960

    # Test 64 / 128 / 256 visual tokens
    for target_tokens in (64, 128, 256):
        print(f"\nTesting uniform: {target_tokens} tokens")

        reducer = VisualTokenReducer(
            hidden_size=hidden_size,
            num_tokens=target_tokens,
            strategy="uniform",
        ).to(device)

        tokens = torch.randn(
            batch_size,
            input_tokens,
            hidden_size,
            device=device,
            requires_grad=True,
        )

        result = reducer(
            tokens,
            return_info=True,
        )

        print("Input:", tuple(tokens.shape))
        print("Output:", tuple(result.tokens.shape))
        print("Indices:", tuple(result.indices.shape))

        assert result.tokens.shape == (
            batch_size,
            target_tokens,
            hidden_size,
        )

        assert result.indices.shape == (
            batch_size,
            target_tokens,
        )

        #Verify selected tokens match original positions
        expected = torch.gather(
            tokens,
            dim=1,
            index=result.indices.unsqueeze(-1).expand(
                -1, -1, hidden_size
            ),
        )

        assert torch.allclose(result.tokens, expected)

        # Backward test
        loss = result.tokens.square().mean()
        loss.backward()

        assert tokens.grad is not None
        assert torch.isfinite(tokens.grad).all()

        print("Backward: PASSED")
    
    # Test 4D input [B, T, N, D]
    print("\nTesting 4D input")

    reducer = VisualTokenReducer(
        hidden_size=hidden_size,
        num_tokens=64,
        strategy="uniform",
    ).to(device)

    tokens_4d = torch.randn(
        2, 3, 512, hidden_size,
        device=device,
    )

    output_4d = reducer(tokens_4d)

    assert output_4d.shape == (2, 3, 64, hidden_size)

    print("4D output:", tuple(output_4d.shape))

    # Test learned strategy
    print("\nTesting learned strategy")

    learned_reducer = VisualTokenReducer(
        hidden_size=hidden_size,
        num_tokens=64,
        strategy="learned",
    ).to(device)

    learned_tokens = torch.randn(
        2, 512, hidden_size,
        device=device,
        requires_grad=True,
    )

    learned_result = learned_reducer(
        learned_tokens,
        return_info=True,
    )

    assert learned_result.tokens.shape == (2, 64, hidden_size)
    assert learned_result.scores.shape == (2, 64)

    # Scores are included to test scorer gradients.
    # This is an auxiliary test, not proof that top-k
    # selection learns from the action prediction loss.
    loss = (
        learned_result.tokens.square().mean()
        + learned_result.scores.mean()
    )

    loss.backward()

    assert learned_tokens.grad is not None
    assert any(
        p.grad is not None
        for p in learned_reducer.scorer.parameters()
    )

    print("Learned forward/backward: PASSED")

    # Test valid-token masking
    print("\nTesting learned mask")

    mask = torch.zeros(
        2, 512,
        dtype=torch.bool,
        device=device,
    )
    mask[:, :300] = True

    masked_result = learned_reducer(
        learned_tokens.detach(),
        token_mask=mask,
        return_info=True,
    )

    selected_valid = torch.gather(
        mask,
        dim=1,
        index=masked_result.indices,
    )

    assert selected_valid.all()

    print("Mask handling: PASSED")

    print("\nVISUAL TOKEN REDUCTION TEST PASSED")


if __name__ == "__main__":
    main()