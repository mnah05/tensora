from pathlib import Path

from tensora.backend import NumpyBackend
from tensora.engine import Engine
from tensora.gguf_file import GgufFile
from tensora.model import ModelWeights
from tensora.sampling import Sampler
from tensora.tokenizer import Tokenizer


def generate(
    engine: Engine,
    tokenizer: Tokenizer,
    sampler: Sampler,
    prompt: str,
    max_tokens: int,
    stop_token_ids: set[int],
) -> str:
    tokens = tokenizer.encode(prompt)
    generated = []
    cache = engine.new_cache(len(tokens) + max(0, max_tokens - 1))

    for _ in range(max_tokens):
        logits = engine.forward(tokens, cache)

        # Select the next token
        next_token = sampler.sample(logits)

        # Stop if the model generates an EOS token
        if next_token in stop_token_ids:
            break

        # The cache already contains the preceding tokens.
        tokens = [next_token]

        # Track newly generated tokens separately
        generated.append(next_token)

    return tokenizer.decode(generated)


def read_max_tokens() -> int:
    default = 16
    while True:
        value = input(f"Max tokens [default {default}]: ").strip()
        if not value:
            return default
        try:
            limit = int(value)
        except ValueError:
            print("Enter a whole number or press Enter for the default.")
            continue
        return limit if limit > 0 else default


def main() -> None:
    prompt = input("Prompt: ")
    while not prompt.strip():
        prompt = input("Please enter a non-empty prompt: ")
    max_tokens = read_max_tokens()

    models_path = Path(__file__).resolve().parents[2] / "models"
    tokenizer = Tokenizer(str(models_path / "tokenizer.json"))
    with GgufFile(str(models_path / "Qwen3-0.6B-Q8_0.gguf")) as gguf:
        model = ModelWeights.from_gguf(gguf)

    backend = NumpyBackend()
    engine = Engine(model, backend)
    sampler = Sampler(tokenizer.vocab_size())

    stop_token_ids = set(tokenizer.encode("<|endoftext|><|im_end|>"))
    print(generate(engine, tokenizer, sampler, prompt, max_tokens, stop_token_ids))


if __name__ == "__main__":
    main()
