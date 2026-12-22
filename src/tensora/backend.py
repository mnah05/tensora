import numpy as np


class NumpyBackend:
    # retrieving pretrained embedding vectors using tokens
    def embed_lookup(self, embedding: np.ndarray, tokens: list[int]) -> np.ndarray:
        return embedding[tokens]

    def rms_norm(self, x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:

        # calc mean sqaure
        mean_square = np.mean(
            x**2,
            axis=-1,
            keepdims=True,
        )
        # Calculate root mean square
        rms = np.sqrt(mean_square + eps)

        # Normalize the input
        normalized = x / rms

        # Apply pretrained normalization weights
        return normalized * weight

    def linear(
        self,
        x: np.ndarray,
        weight: np.ndarray,
    ) -> np.ndarray:

        return x @ weight.T

    def split_heads(
        self,
        x: np.ndarray,
        num_heads: int,
        head_dim: int,
    ) -> np.ndarray:

        return x.reshape(
            x.shape[0],
            num_heads,
            head_dim,
        )

    def rope(
        self,
        x: np.ndarray,
        positions: np.ndarray,
        theta: float,
        interleaved: bool = False,
    ) -> np.ndarray:

        head_dim = x.shape[-1]

        # Calculate rotation frequencies
        frequencies = 1.0 / (
            theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
        )

        # Calculate angles for each token position
        angles = positions[:, None] * frequencies[None, :]

        # Broadcast across attention heads
        cos = np.cos(angles).astype(x.dtype)[:, None, :]
        sin = np.sin(angles).astype(x.dtype)[:, None, :]

        if interleaved:
            first = x[..., 0::2]
            second = x[..., 1::2]

            result = np.empty_like(x)

            result[..., 0::2] = first * cos - second * sin
            result[..., 1::2] = first * sin + second * cos

            return result

        # Half-split layout
        first, second = np.split(x, 2, axis=-1)

        rotated_first = first * cos - second * sin
        rotated_second = first * sin + second * cos

        return np.concatenate(
            [rotated_first, rotated_second],
            axis=-1,
        )

    def softmax(self,x : np.ndarray) -> np.ndarray:

        # subtract the max to prevent numerical flow
        shifted = x - np.max(
                x,
                axis=-1,
                keepdims=True,
                )
            # Apply the exponential function
        exp = np.exp(shifted)

        # Divide by the sum to normalize the scores
        return exp / np.sum(
            exp,
            axis=-1,
            keepdims=True,
        )
    def attention(
    self,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:

        seq_len, num_q_heads, head_dim = q.shape
        num_kv_heads = k.shape[1]

        # 1. Grouped-query attention
        # Repeat KV heads to match query heads
        groups = num_q_heads // num_kv_heads

        k = np.repeat(k, groups, axis=1)
        v = np.repeat(v, groups, axis=1)

        # 2. Move the heads dimension to the front
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)

        # 3. Calculate attention scores
        scores = q @ k.transpose(0, 2, 1)

        # 4. Scale the attention scores
        scores = scores / np.sqrt(head_dim)

        # 5. Create causal mask
        mask = np.triu(
            np.ones((seq_len, seq_len), dtype=bool),
            k=1,
        )

        # Prevent attention to future tokens
        scores = np.where(mask, -np.inf, scores)

        # 6. Normalize attention scores
        weights = self.softmax(scores)

        # 7. Calculate weighted sum of value vectors
        output = weights @ v

        # 8. Restore original dimension order
        return output.transpose(1, 0, 2)

    def merge_heads(self, x: np.ndarray) -> np.ndarray:
        return x.reshape(x.shape[0], -1)

    def silu(self, x: np.ndarray) -> np.ndarray:
        return x / (1 + np.exp(-x))

    def swiglu(
    self,
    gate: np.ndarray,
    up: np.ndarray,
) -> np.ndarray:
        return self.silu(gate) * up