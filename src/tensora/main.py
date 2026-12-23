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
    if max_tokens <= 0:
        return ""

    # 1. Prepare the prompt. The final prediction never goes back into the model.
    prompt_tokens = tokenizer.encode(prompt)
    cache = engine.new_cache(len(prompt_tokens) + max_tokens - 1)

    # 2. Prefill once. The prompt gives us enough information to predict token 1.
    logits = engine.prefill(prompt_tokens, cache)
    first_token = sampler.sample(logits)
    if first_token in stop_token_ids:
        return ""
    generated = [first_token]

    # 3. Decode tokens 2 onward. Only the latest token is missing from the cache.
    while len(generated) < max_tokens:
        logits = engine.decode_step(generated[-1], cache)
        next_token = sampler.sample(logits)
        if next_token in stop_token_ids:
            break
        generated.append(next_token)

    # 4. Convert the generated token IDs into text.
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
