import numpy as np


class KVCache:
    def __init__(
        self,
        num_layers: int,
        max_seq_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype=np.float32,
    ):
        self.max_seq_len = max_seq_len

        # Cache dimensions
        shape = (
            num_layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
        )

        # Preallocate memory for keys and values
        self.keys = np.zeros(shape, dtype=dtype)
        self.values = np.zeros(shape, dtype=dtype)

        # Track stored token count for each layer
        self.lengths = np.zeros(num_layers, dtype=np.int64)

    def update(
        self,
        layer_idx: int,
        k: np.ndarray,
        v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        # Validate layer index
        if not 0 <= layer_idx < self.keys.shape[0]:
            raise IndexError("Invalid layer index")

        # Validate incoming tensor shapes
        if (
            k.shape != v.shape
            or k.ndim != 3
            or k.shape[1:] != self.keys.shape[2:]
        ):
            raise ValueError("Invalid key or value shape")

        # Number of incoming tokens
        seq_len = k.shape[0]

        # Calculate insertion positions
        start_pos = int(self.lengths[layer_idx])
        end_pos = start_pos + seq_len

        # Prevent cache overflow
        if end_pos > self.max_seq_len:
            raise ValueError("KV cache capacity exceeded")

        # Store newly calculated keys and values
        self.keys[layer_idx, start_pos:end_pos] = k
        self.values[layer_idx, start_pos:end_pos] = v

        # Update stored token count
        self.lengths[layer_idx] = end_pos

        # Return complete valid history for attention
        return (
            self.keys[layer_idx, :end_pos],
            self.values[layer_idx, :end_pos],
        )

    def reset(self) -> None:
        # Mark every layer as empty without reallocating memory
        self.lengths.fill(0)