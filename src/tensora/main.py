from pathlib import Path
from time import perf_counter

from tensora.gguf_file import GgufFile
from tensora.model import ModelWeights


def main() -> None:
    model_path = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "Qwen3-0.6B-Q8_0.gguf"
    )

    start = perf_counter()

    gguf = GgufFile(str(model_path))
    model = ModelWeights.from_gguf(gguf)

    elapsed = perf_counter() - start

    print("Model loaded successfully!")
    print("Loading time:", elapsed, "seconds")

    print("\nConfiguration:")
    print(model.config)

    print("\nModel weights:")
    print("Embedding:", model.token_embed.shape)
    print("Total layers:", len(model.layers))
    print("Output norm:", model.output_norm.shape)
    print("LM head:", model.lm_head.shape)

    print("\nFirst layer:")
    print("Wq:", model.layers[0].w_q.shape)
    print("Wk:", model.layers[0].w_k.shape)
    print("Wv:", model.layers[0].w_v.shape)

    print("\nWeight tying:", model.lm_head is model.token_embed)


if __name__ == "__main__":
    main()
