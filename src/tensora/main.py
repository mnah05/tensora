from pathlib import Path
from time import perf_counter

import numpy as np

from tensora.backend import NumpyBackend
from tensora.gguf_file import GgufFile
from tensora.model import ModelWeights
from tensora.tokenizer import Tokenizer


def main() -> None:
    models_path = Path(__file__).resolve().parents[2] / "models"

    # ==========================================
    # 1. Tokenization
    # ==========================================

    tokenizer = Tokenizer(str(models_path / "tokenizer.json"))
    prompt = "The capital of France is"

    tokens = tokenizer.encode(prompt)

    print("Prompt:", prompt)
    print("Tokens:", tokens)
    print("Token count:", len(tokens))
    print("Decoded:", tokenizer.decode(tokens))
    print("Vocabulary size:", tokenizer.vocab_size())

    # ==========================================
    # 2. Load pretrained model
    # ==========================================

    model_path = models_path / "Qwen3-0.6B-Q8_0.gguf"
    start = perf_counter()

    gguf = GgufFile(str(model_path))
    model = ModelWeights.from_gguf(gguf)

    elapsed = perf_counter() - start

    config = model.config
    layer = model.layers[0]
    backend = NumpyBackend()

    print("\nModel loaded successfully!")
    print("Loading time:", elapsed, "seconds")

    print("\nConfiguration:")
    print(config)

    print("\nModel weights:")
    print("Embedding:", model.token_embed.shape)
    print("Total layers:", len(model.layers))
    print("Output norm:", model.output_norm.shape)
    print("LM head:", model.lm_head.shape)

    print("\nFirst layer:")
    print("Wq:", layer.w_q.shape)
    print("Wk:", layer.w_k.shape)
    print("Wv:", layer.w_v.shape)

    print("\nWeight tying:", model.lm_head is model.token_embed)

    # ==========================================
    # 3. Embedding lookup
    # ==========================================

    hidden = backend.embed_lookup(
        model.token_embed,
        tokens,
    )

    print("\nEmbedding lookup:")
    print("Tokens:", tokens)
    print("Hidden shape:", hidden.shape)
    print("Data type:", hidden.dtype)
    print("First 5 values:", hidden[0, :5])

    assert hidden.shape == (
        len(tokens),
        config.hidden_dim,
    )

    # ==========================================
    # 4. Attention RMSNorm
    # ==========================================

    normalized = backend.rms_norm(
        hidden,
        layer.attn_norm,
        config.rms_norm_eps,
    )

    print("\nRMSNorm:")
    print("Input shape:", hidden.shape)
    print("Weight shape:", layer.attn_norm.shape)
    print("Output shape:", normalized.shape)
    print("Before:", hidden[0, :5])
    print("After:", normalized[0, :5])

    assert normalized.shape == hidden.shape
    assert np.isfinite(normalized).all()

    # ==========================================
    # 5. QKV projections
    # ==========================================

    q = backend.linear(normalized, layer.w_q)
    k = backend.linear(normalized, layer.w_k)
    v = backend.linear(normalized, layer.w_v)

    print("\nQKV projections:")
    print("Q shape:", q.shape)
    print("K shape:", k.shape)
    print("V shape:", v.shape)

    print("Q first 5 values:", q[0, :5])
    print("K first 5 values:", k[0, :5])
    print("V first 5 values:", v[0, :5])

    assert q.shape == (len(tokens), config.q_dim)
    assert k.shape == (len(tokens), config.kv_dim)
    assert v.shape == (len(tokens), config.kv_dim)

    # ==========================================
    # 6. Split attention heads
    # ==========================================

    q = backend.split_heads(
        q,
        config.num_q_heads,
        config.head_dim,
    )

    k = backend.split_heads(
        k,
        config.num_kv_heads,
        config.head_dim,
    )

    v = backend.split_heads(
        v,
        config.num_kv_heads,
        config.head_dim,
    )

    print("\nAttention heads:")
    print("Q:", q.shape)
    print("K:", k.shape)
    print("V:", v.shape)

    # ==========================================
    # 7. QK normalization
    # ==========================================

    if config.has_qk_norm:
        q = backend.rms_norm(
            q,
            layer.q_norm,
            config.rms_norm_eps,
        )

        k = backend.rms_norm(
            k,
            layer.k_norm,
            config.rms_norm_eps,
        )

    print("\nQK normalization:")
    print("Q shape:", q.shape)
    print("K shape:", k.shape)
    print("Q first head:", q[0, 0, :5])
    print("K first head:", k[0, 0, :5])

    assert np.isfinite(q).all()
    assert np.isfinite(k).all()

    # ==========================================
    # 8. RoPE
    # ==========================================

    positions = np.arange(len(tokens))

    q_rotated = backend.rope(
        q,
        positions,
        config.rope_theta,
    )

    k_rotated = backend.rope(
        k,
        positions,
        config.rope_theta,
    )

    print("\nRoPE (half-split):")

    for name, heads, rotated in (
        ("Q", q, q_rotated),
        ("K", k, k_rotated),
    ):
        # Position zero must remain unchanged
        np.testing.assert_array_equal(
            rotated[0],
            heads[0],
        )

        # Rotation must preserve vector lengths
        np.testing.assert_allclose(
            np.linalg.norm(rotated, axis=-1),
            np.linalg.norm(heads, axis=-1),
            rtol=1e-6,
            atol=1e-6,
        )

        # Verify first rotation pair at position 1
        a = heads[1, :, 0]
        b = heads[1, :, config.head_dim // 2]

        np.testing.assert_allclose(
            rotated[1, :, 0],
            a * np.cos(1.0) - b * np.sin(1.0),
            rtol=1e-5,
            atol=1e-6,
        )

        print(f"{name} {rotated.shape} passed")
        print("Position 1 before:", heads[1, 0, :5])
        print("Position 1 after:", rotated[1, 0, :5])

    # ==========================================
    # 9. Softmax
    # ==========================================

    scores = np.array(
        [2.0, 1.0, 3.0],
        dtype=np.float32,
    )

    probs = backend.softmax(scores)

    print("\nSoftmax:")
    print("Scores:", scores)
    print("Weights:", probs)
    print("Sum:", probs.sum())

    np.testing.assert_allclose(
        probs,
        [0.24472847, 0.09003057, 0.66524096],
        rtol=1e-6,
    )

    np.testing.assert_allclose(probs.sum(), 1.0)

    # ==========================================
    # 10. Grouped-query attention
    # ==========================================

    attention_output = backend.attention(
        q_rotated,
        k_rotated,
        v,
    )

    print("\nAttention:")
    print("Q shape:", q_rotated.shape)
    print("K shape:", k_rotated.shape)
    print("V shape:", v.shape)
    print("Output shape:", attention_output.shape)
    print("First 5 values:", attention_output[0, 0, :5])

    assert attention_output.shape == (
        len(tokens),
        config.num_q_heads,
        config.head_dim,
    )

    assert np.isfinite(attention_output).all()

    # First token can only attend to itself.
    # Verify this across every query head.
    groups = config.num_q_heads // config.num_kv_heads

    expected_first_token = np.repeat(
        v[0],
        groups,
        axis=0,
    )

    np.testing.assert_allclose(
        attention_output[0],
        expected_first_token,
        rtol=1e-5,
        atol=1e-6,
    )

    # Changing the final token's value must not
    # affect attention outputs for earlier tokens.
    modified_v = v.copy()
    modified_v[-1] += 10.0

    modified_attention = backend.attention(
        q_rotated,
        k_rotated,
        modified_v,
    )

    np.testing.assert_allclose(
        attention_output[:-1],
        modified_attention[:-1],
        rtol=1e-5,
        atol=1e-6,
    )

    print("Causal masking: PASSED")
    print("All values finite: PASSED")

    # ==========================================
    # 11. Merge attention heads
    # ==========================================

    merged = backend.merge_heads(attention_output)

    print("\nMerge heads:")
    print("Before:", attention_output.shape)
    print("After:", merged.shape)

    assert merged.shape == (
        len(tokens),
        config.q_dim,
    )

    np.testing.assert_array_equal(
        merged.reshape(attention_output.shape),
        attention_output,
    )

    print("Merge heads: PASSED")

    # ==========================================
    # 12. Attention output projection
    # ==========================================

    projected = backend.linear(
        merged,
        layer.w_o,
    )

    print("\nAttention output projection:")
    print("Input:", merged.shape)
    print("Weight:", layer.w_o.shape)
    print("Output:", projected.shape)

    assert projected.shape == hidden.shape
    assert np.isfinite(projected).all()

    # ==========================================
    # 13. First residual connection
    # ==========================================

    hidden = hidden + projected

    print("\nAttention residual:")
    print("Hidden shape:", hidden.shape)

    # ==========================================
    # 14. FFN RMSNorm
    # ==========================================

    ffn_normalized = backend.rms_norm(
        hidden,
        layer.ffn_norm,
        config.rms_norm_eps,
    )

    print("\nFFN RMSNorm:")
    print("Output shape:", ffn_normalized.shape)

    # ==========================================
    # 15. Gate and up projections
    # ==========================================

    gate = backend.linear(
        ffn_normalized,
        layer.w_gate,
    )

    up = backend.linear(
        ffn_normalized,
        layer.w_up,
    )

    print("\nFFN projections:")
    print("Gate:", gate.shape)
    print("Up:", up.shape)

    assert gate.shape == (
        len(tokens),
        config.ffn_dim,
    )

    assert up.shape == gate.shape

    # ==========================================
    # 16. Test SiLU independently
    # ==========================================

    silu_input = np.array(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        dtype=np.float32,
    )

    silu_output = backend.silu(silu_input)

    print("\nSiLU:")
    print("Input:", silu_input)
    print("Output:", silu_output)

    np.testing.assert_allclose(
        silu_output,
        [-0.23840584, -0.26894142, 0.0,
         0.73105858, 1.76159416],
        rtol=1e-6,
        atol=1e-6,
    )

    print("SiLU: PASSED")

    # ==========================================
    # 17. SwiGLU activation
    # ==========================================

    activated = backend.swiglu(gate, up)

    print("\nSwiGLU:")
    print("Gate shape:", gate.shape)
    print("Up shape:", up.shape)
    print("Output shape:", activated.shape)

    assert activated.shape == gate.shape
    assert np.isfinite(activated).all()

    np.testing.assert_allclose(
        activated,
        backend.silu(gate) * up,
        rtol=1e-6,
        atol=1e-6,
    )

    print("SwiGLU: PASSED")

    # ==========================================
    # 18. FFN down projection
    # ==========================================

    ffn_output = backend.linear(
        activated,
        layer.w_down,
    )

    print("\nFFN down projection:")
    print("Input:", activated.shape)
    print("Weight:", layer.w_down.shape)
    print("Output:", ffn_output.shape)

    assert ffn_output.shape == hidden.shape
    assert np.isfinite(ffn_output).all()

    # ==========================================
    # 19. Second residual connection
    # ==========================================

    hidden = hidden + ffn_output

    assert hidden.shape == (
        len(tokens),
        config.hidden_dim,
    )

    assert np.isfinite(hidden).all()

    print("\nFinal layer output:")
    print("Shape:", hidden.shape)
    print("First 5 values:", hidden[0, :5])

    print("\n" + "=" * 45)
    print("ALL BACKEND TESTS PASSED")
    print("FIRST TRANSFORMER LAYER EXECUTED")
    print("=" * 45)


if __name__ == "__main__":
    main()