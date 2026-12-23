import numpy as np


class Sampler:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def sample(self, logits: np.ndarray) -> int:
        # Exclude padded vocabulary entries
        valid_logits = logits[:self.vocab_size]

        # Select the token with the highest logit
        return int(np.argmax(valid_logits))