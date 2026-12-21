from dataclasses import dataclass

import numpy as np

from tensora.gguf_file import GgufFile


# Note 1: ModelConfig holds the settings needed to interpret the weights.
# Note 2: A dataclass generates an initializer from the fields, so cls(...) can fill them by name.
@dataclass
class ModelConfig:
    # Note 3: Each token ID selects one of vocab_size embedding rows.
    vocab_size: int
    # Note 4: Each token carries hidden_dim features between Transformer blocks.
    hidden_dim: int
    # Note 5: The feed-forward network (FFN) expands to this width before projecting back.
    ffn_dim: int
    # Note 6: This determines how many blocks to load and execute in sequence.
    num_layers: int
    # Note 7: Several query heads can share a pair of key and value heads.
    num_q_heads: int
    num_kv_heads: int
    # Note 8: Each head processes a vector of this length.
    head_dim: int

    # Note 9: RoPE uses this base to set how fast feature pairs rotate with token position.
    rope_theta: float = 10000.0
    # Note 10: RMSNorm adds epsilon to the mean square before taking its square root to avoid division by zero.
    rms_norm_eps: float = 1e-6
    # Note 11: Qwen3 normalizes queries and keys separately before attention.
    has_qk_norm: bool = False

    # Note 12: @property lets callers read config.q_dim without storing a second copy of the dimension.
    @property
    def q_dim(self) -> int:
        # Note 13: Here, 16 query heads with 128 features each produce 2048 features per token.
        return self.num_q_heads * self.head_dim

    # Note 14: Keys and values each have 8 heads of width 128 here, giving 1024 features apiece.
    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    # Note 15: A class method receives the class as cls and builds an instance from file metadata.
    @classmethod
    def from_gguf(cls, gguf: GgufFile) -> "ModelConfig":
        # Note 16: The architecture determines which metadata keys and tensors to expect.
        arch = gguf.get_string("general.architecture")
        if arch != "qwen3":
            raise ValueError(f"Unsupported architecture: {arch}")

        # Note 17: Reading the tensor shape lets us count tokens without decoding the full embedding matrix.
        embedding = gguf.require_tensor("token_embd.weight")
        return cls(
            # Note 18: GGUF lists width first and vocabulary size second. NumPy uses one row per token.
            vocab_size=int(embedding.shape[1]),
            # Note 19: The architecture prefix produces keys such as qwen3.embedding_length.
            hidden_dim=gguf.get_unsigned(f"{arch}.embedding_length"),
            ffn_dim=gguf.get_unsigned(f"{arch}.feed_forward_length"),
            num_layers=gguf.get_unsigned(f"{arch}.block_count"),
            num_q_heads=gguf.get_unsigned(f"{arch}.attention.head_count"),
            num_kv_heads=gguf.get_unsigned(f"{arch}.attention.head_count_kv"),
            head_dim=gguf.get_unsigned(f"{arch}.attention.key_length"),
            rope_theta=gguf.get_float(f"{arch}.rope.freq_base"),
            rms_norm_eps=gguf.get_float(f"{arch}.attention.layer_norm_rms_epsilon"),
            has_qk_norm=True,
        )


# Note 20: One LayerWeights stores 11 arrays for one block. Loading them runs no attention or FFN math.
@dataclass
class LayerWeights:
    # Note 21: RMSNorm uses this learned scale on the input to attention.
    # Attention normalization
    attn_norm: np.ndarray

    # Note 22: These matrices project the same input into queries, keys and values.
    # Attention projections
    # Note 23: Queries describe what each token looks for.
    w_q: np.ndarray
    # Note 24: Attention compares queries with keys to score matches between tokens.
    w_k: np.ndarray
    # Note 25: Values carry the information combined using the attention weights.
    w_v: np.ndarray
    # Note 26: The output projection mixes the heads and restores the hidden width.
    w_o: np.ndarray

    # Note 27: These scales apply within each head, so each has head_dim entries.
    # Query and key normalization
    q_norm: np.ndarray
    k_norm: np.ndarray

    # Note 28: The FFN has its own RMSNorm scale for the hidden state after attention.
    # FFN normalization
    ffn_norm: np.ndarray

    # Note 29: The activated gate controls how much of each expanded feature passes through.
    # Feed-forward network
    w_gate: np.ndarray
    # Note 30: The up projection expands the input from hidden_dim to ffn_dim.
    w_up: np.ndarray
    # Note 31: The down projection maps the gated features back to hidden_dim.
    w_down: np.ndarray

    @classmethod
    def from_gguf(cls, gguf: GgufFile, layer_id: int) -> "LayerWeights":
        # Note 32: Layer IDs start at zero. The sixth block uses the prefix blk.5.
        prefix = f"blk.{layer_id}."
        # Note 33: Each field below maps a short Python name to a tensor in that block.
        return cls(
            attn_norm=gguf.load_weights(prefix + "attn_norm.weight"),
            w_q=gguf.load_weights(prefix + "attn_q.weight"),
            w_k=gguf.load_weights(prefix + "attn_k.weight"),
            w_v=gguf.load_weights(prefix + "attn_v.weight"),
            w_o=gguf.load_weights(prefix + "attn_output.weight"),
            q_norm=gguf.load_weights(prefix + "attn_q_norm.weight"),
            k_norm=gguf.load_weights(prefix + "attn_k_norm.weight"),
            ffn_norm=gguf.load_weights(prefix + "ffn_norm.weight"),
            w_gate=gguf.load_weights(prefix + "ffn_gate.weight"),
            w_up=gguf.load_weights(prefix + "ffn_up.weight"),
            w_down=gguf.load_weights(prefix + "ffn_down.weight"),
        )


# Note 34: ModelWeights collects the settings, all blocks and the input and output arrays.
@dataclass
class ModelWeights:
    config: ModelConfig

    # Note 35: Index this matrix by token ID to get the starting vector for that token.
    token_embed: np.ndarray
    # Note 36: The list order matches the order in which the model processes hidden states.
    layers: list[LayerWeights]

    # Note 37: After the last block, RMSNorm uses output_norm to scale the normalized features.
    output_norm: np.ndarray
    # Note 38: The language modeling head produces one score (logit) per vocabulary entry.
    lm_head: np.ndarray


    @classmethod
    def from_gguf(cls,gguf: GgufFile):
        # Note 39: Read the configuration first so the loader knows how many blocks to expect.
        config = ModelConfig.from_gguf(gguf)

        # Note 40: Decoding produces a NumPy matrix shaped (vocab_size, hidden_dim).
        token_embd = gguf.load_weights("token_embd.weight")

        # Note 41: Loading every layer now keeps the decoded arrays in memory for later inference.
        layers = [
            LayerWeights.from_gguf(gguf, i)
            for i in range(config.num_layers)
        ]

        output_norm = gguf.load_weights("output_norm.weight")

        # Note 42: Some models store a separate matrix for scoring the next token.
        if gguf.find_tensor("output.weight") is not None:
            lm_head = gguf.load_weights("output.weight")
        else:
            # Note 43: Weight tying reuses the embedding array for output scoring without copying it.
            lm_head = token_embd

        return cls(
            config=config,
            token_embed=token_embd,
            layers=layers,
            output_norm=output_norm,
            lm_head=lm_head,
        )