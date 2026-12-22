from tokenizers import Tokenizer as BackendTokenizer


class Tokenizer:
    def __init__(self, path: str) -> None:
        self.tokenizer = BackendTokenizer.from_file(path).compile()

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(
            text,
            add_special_tokens=False,
        ).ids

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)

    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()
