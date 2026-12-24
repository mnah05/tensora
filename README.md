# Tensora

Tensora is a small, readable inference engine that runs the Qwen3-0.6B language model from a GGUF file using NumPy. It runs on the CPU and uses a per-layer key-value (KV) cache for greedy text generation.

## Videos

- [I Visualised Attention in Transformers](https://youtu.be/RNF0FvRjGZk)
- [The KV Cache: Memory Usage in Transformers](https://youtu.be/80bIUggRJf4)
- [The math behind Attention: Keys, Queries, and Values matrices](https://youtu.be/UPtG_38Oq8o)

## Requirements

- Python 3.15+ (see `.python-version`)
- [uv](https://docs.astral.sh/uv/)
- The model files in `models/` (ignored by Git)

Run these commands from the repository root to download the model and tokenizer.

```bash
mkdir -p models

curl -fL -o models/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf

curl -fL -o models/tokenizer.json \
  https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json
```

Install the dependencies with uv.

```bash
uv sync
```

## Run

```bash
uv run tensora
```

Enter a prompt and the maximum number of new tokens. Press Enter at the second prompt to use the default of 16.

```text
Prompt: The capital of France is
Max tokens [default 16]: 3
 Paris. The
```

## How it works

Tensora loads the tokenizer and dequantizes the Q8_0 weights from the GGUF file. Each call to `generate` creates a fresh KV cache shared across the steps of that request.

1. **Process the prompt (prefill).** The tokenizer converts the prompt to token IDs. The engine looks up their embeddings and runs all prompt positions through 28 Transformer layers. Each layer stores its keys after rotary position encoding (RoPE) and its values in the cache.
2. **Choose a token.** The engine applies RMSNorm and the language model head to the last position. The greedy sampler selects the highest logit in the tokenizer’s vocabulary, ignoring padded entries.
3. **Continue one token at a time (decode).** The engine passes only the newly selected token through the layers. Its position starts at the cached token count. Each layer adds the new key and value, then attends to the entire history including the current token.

Generation stops at the token limit or an end-of-text or end-of-turn token. The CLI prints only the continuation, excluding the stop token.

### Follow the code

Start in [`generate()`](src/tensora/main.py). The first sample happens before the loop. With a limit of one token, the loop never runs.

| Step | Input | Result |
| --- | --- | --- |
| `engine.prefill(prompt_tokens, cache)` | Entire prompt and an empty cache | Prompt stored in the cache, scores for token 1 |
| `sampler.sample(logits)` | Scores for the next token | One token ID |
| `engine.decode_step(last_token, cache)` | Latest sampled ID and the existing cache | One more cached token, scores for the following token |
| `tokenizer.decode(generated)` | All generated IDs | Readable text |

Both model steps use [`Engine.forward()`](src/tensora/engine.py). To see the cache grow, inspect `cache.lengths[0]` after each call. It counts the tokens stored in the first layer.

### KV cache

For the five-token prompt above, generating three tokens takes three forward passes.

| Pass | Tokens processed | Positions available to attention |
| --- | --- | --- |
| 1 | All five prompt tokens | 1–5, with causal masking |
| 2 | First generated token | 1–6 |
| 3 | Second generated token | 1–7 |

The third pass predicts the final token, so it never needs to enter the cache. For a positive token limit, Tensora reserves space for `prompt length + token limit - 1` positions. Caching avoids recomputing earlier projections, while attention still reads a growing history.

When calling the engine directly, pass only new token IDs to `engine.forward(tokens, cache)`. Use `engine.forward(tokens)` with the full sequence for an uncached comparison.

## Project layout

| File | Purpose |
| --- | --- |
| `src/tensora/main.py` | CLI and generation loop |
| `src/tensora/engine.py` | Qwen3 forward pass and cache updates |
| `src/tensora/backend.py` | NumPy implementations of the model operations |
| `src/tensora/model.py` | Model configuration and weight loading |
| `src/tensora/gguf_file.py` | GGUF metadata and tensor reader |
| `src/tensora/tokenizer.py` | Tokenizer wrapper |
| `src/tensora/sampling.py` | Greedy token sampler |
| `src/tensora/kv_cache.py` | Per-layer key and value storage |
| `tests/` | Unit and integration tests |

## Tests

```bash
uv run python -m unittest discover -s tests -v
```

Download both files into `models/` before running the tests. The integration test compares cached and uncached logits for multi-token and single-token updates and checks greedy generation.
