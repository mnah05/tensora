import numpy as np

from .model import ModelWeights, LayerWeights
from .kv_cache import KVCache
from .backend import NumpyBackend


class Engine:
    def __init__(
        self,
        model: ModelWeights,
        backend: NumpyBackend,
    ) -> None:
        self.model = model
        self.backend = backend
        self.config = model.config

    def new_cache(self, capacity: int) -> KVCache:
        cfg = self.config
        return KVCache(cfg.num_layers, capacity, cfg.num_kv_heads, cfg.head_dim)

    def prefill(self, prompt_tokens: list[int], cache: KVCache) -> np.ndarray:
        """Cache the whole prompt and return logits for the first new token."""
        if cache.lengths.any():
            raise ValueError("Prefill requires an empty KV cache")
        return self.forward(prompt_tokens, cache)

    def decode_step(self, last_token: int, cache: KVCache) -> np.ndarray:
        """Cache one generated token and return logits for the next one."""
        if not cache.lengths.any():
            raise ValueError("Run prefill before decoding")
        return self.forward([last_token], cache)

    def forward_layer(
        self,
        hidden: np.ndarray,
        layer: LayerWeights,
        positions: np.ndarray,
        layer_idx: int,
        cache: KVCache | None,
    ) -> np.ndarray:

        cfg = self.config
        ops = self.backend

        # Save the original hidden representations
        residual = hidden


        x = ops.rms_norm(
            hidden,
            layer.attn_norm,
            cfg.rms_norm_eps,
        )

        # QKV projections
        q = ops.linear(x, layer.w_q)
        k = ops.linear(x, layer.w_k)
        v = ops.linear(x, layer.w_v)

        # Split into attention heads
        q = ops.split_heads(q, cfg.num_q_heads, cfg.head_dim)
        k = ops.split_heads(k, cfg.num_kv_heads, cfg.head_dim)
        v = ops.split_heads(v, cfg.num_kv_heads, cfg.head_dim)

        # QK normalization
        if cfg.has_qk_norm:
            q = ops.rms_norm(q, layer.q_norm, cfg.rms_norm_eps)
            k = ops.rms_norm(k, layer.k_norm, cfg.rms_norm_eps)

        # Apply positional information
        q = ops.rope(q, positions, cfg.rope_theta)
        k = ops.rope(k, positions, cfg.rope_theta)

        if cache is not None:
            k, v = cache.update(layer_idx, k, v)

        # Grouped-query causal attention
        attn = ops.attention(q, k, v)

        # Merge attention heads
        attn = ops.merge_heads(attn)

        # Output projection
        attn = ops.linear(attn, layer.w_o)

        # Attention residual connection
        hidden = residual + attn

        # Save the attention block's output
        residual = hidden

        # FFN normalization
        x = ops.rms_norm(
            hidden,
            layer.ffn_norm,
            cfg.rms_norm_eps,
        )

        # Gate and up projections
        gate = ops.linear(x, layer.w_gate)
        up = ops.linear(x, layer.w_up)

        # SwiGLU activation
        x = ops.swiglu(gate, up)

        # Down projection
        x = ops.linear(x, layer.w_down)

        # FFN residual connection
        hidden = residual + x

        return hidden

    def forward(self, tokens: list[int], cache: KVCache | None = None) -> np.ndarray:
        cfg = self.config
        ops = self.backend

        if not tokens:
            raise ValueError("Token sequence cannot be empty")

        # Generate absolute token positions
        start = 0 if cache is None else int(cache.lengths[0])
        positions = np.arange(start, start + len(tokens))

        # Convert token IDs into embedding vectors
        hidden = ops.embed_lookup(
            self.model.token_embed,
            tokens,
        )

        # Execute all 28 Transformer layers
        for layer_idx, layer in enumerate(self.model.layers):
            hidden = self.forward_layer(
                hidden,
                layer,
                positions,
                layer_idx,
                cache,
            )

        # Select the last token's hidden representation
        last_hidden = hidden[-1:]

        # Apply final RMSNorm
        last_hidden = ops.rms_norm(
            last_hidden,
            self.model.output_norm,
            cfg.rms_norm_eps,
        )

        # Project into vocabulary space
        logits = ops.linear(
            last_hidden,
            self.model.lm_head,
        )

        return logits[0]
