import subprocess
import sys
import unittest
from pathlib import Path


class MainTests(unittest.TestCase):
    def test_import_is_quiet_and_exposes_entry_point(self):
        result = subprocess.run(
            [sys.executable, "-c", "from tensora.main import main"],
            cwd=Path(__file__).resolve().parents[1] / "src" / "tensora",
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout, "")

    def test_bundled_model_dimensions(self):
        import numpy as np
        from tensora.main import (
            Engine, GgufFile, ModelWeights, NumpyBackend, Sampler, Tokenizer, generate,
        )

        models = Path(__file__).resolve().parents[1] / "models"
        tokenizer = Tokenizer(str(models / "tokenizer.json"))
        prompt = "The capital of France is"
        tokens = tokenizer.encode(prompt)
        self.assertEqual(tokens, [785, 6722, 315, 9625, 374])
        self.assertEqual(tokenizer.decode(tokens), prompt)
        self.assertEqual(tokenizer.vocab_size(), 151669)
        with GgufFile(str(models / "Qwen3-0.6B-Q8_0.gguf")) as gguf:
            model = ModelWeights.from_gguf(gguf)
        self.assertEqual(model.token_embed.shape, (151936, 1024))
        self.assertEqual(len(model.layers), 28)
        self.assertEqual(model.output_norm.shape, (1024,))
        self.assertIs(model.lm_head, model.token_embed)
        backend = NumpyBackend()
        hidden = backend.embed_lookup(model.token_embed, tokens)
        self.assertEqual(hidden.shape, (5, 1024))
        self.assertEqual(hidden.dtype, np.float32)

        engine = Engine(model, backend)
        cache = engine.new_cache(len(tokens))
        engine.prefill(tokens[:2], cache)
        for start, end in [(2, 4), (4, 5)]:
            if end - start == 1:
                cached = engine.decode_step(tokens[start], cache)
            else:
                cached = engine.forward(tokens[start:end], cache)
            full = engine.forward(tokens[:end])
            np.testing.assert_allclose(cached, full, atol=1e-3, rtol=1e-4)
            np.testing.assert_array_equal(cache.lengths, end)

        sampler = Sampler(tokenizer.vocab_size())
        first = sampler.sample(full)
        second = sampler.sample(engine.forward(tokens + [first]))
        self.assertEqual(generate(engine, tokenizer, sampler, prompt, 0, set()), "")
        self.assertEqual(generate(engine, tokenizer, sampler, prompt, 2, {first}), "")
        self.assertEqual(
            generate(engine, tokenizer, sampler, prompt, 1, set()),
            tokenizer.decode([first]),
        )
        self.assertEqual(
            generate(engine, tokenizer, sampler, prompt, 3, {second}),
            tokenizer.decode([first]),
        )
        self.assertEqual(
            generate(engine, tokenizer, sampler, prompt, 2, set()),
            tokenizer.decode([first, second]),
        )

    def test_mapping_released_after_load_and_interrupt(self):
        import weakref
        from tensora.gguf_file import GgufFile

        path = Path(__file__).resolve().parents[1] / "models" / "Qwen3-0.6B-Q8_0.gguf"
        with GgufFile(str(path)) as gguf:
            mapping = weakref.ref(gguf.reader.data._mmap)
            norm = gguf.load_weights("output_norm.weight")
            expected = float(norm[0])
        self.assertIsNone(mapping())
        self.assertEqual(float(norm[0]), expected)
        gguf.close()
        with self.assertRaisesRegex(ValueError, "closed"):
            gguf.load_weights("output_norm.weight")

        with self.assertRaises(KeyboardInterrupt):
            with GgufFile(str(path)) as gguf:
                mapping = weakref.ref(gguf.reader.data._mmap)
                raise KeyboardInterrupt
        self.assertIsNone(mapping())

    def test_first_layer_dimensions(self):
        from tensora.gguf_file import GgufFile
        from tensora.model import LayerWeights, ModelConfig

        path = Path(__file__).resolve().parents[1] / "models" / "Qwen3-0.6B-Q8_0.gguf"
        gguf = self.enterContext(GgufFile(str(path)))
        config = ModelConfig.from_gguf(gguf)
        self.assertEqual((config.q_dim, config.kv_dim), (2048, 1024))
        layer = LayerWeights.from_gguf(gguf, 0)
        self.assertEqual(layer.attn_norm.shape, (1024,))
        self.assertEqual(layer.w_q.shape, (2048, 1024))
        self.assertEqual(layer.w_k.shape, (1024, 1024))
        self.assertEqual(layer.w_v.shape, (1024, 1024))
        self.assertEqual(layer.w_o.shape, (1024, 2048))
        self.assertEqual(layer.q_norm.shape, (128,))
        self.assertEqual(layer.k_norm.shape, (128,))
        self.assertEqual(layer.ffn_norm.shape, (1024,))
        self.assertEqual(layer.w_gate.shape, (3072, 1024))
        self.assertEqual(layer.w_up.shape, (3072, 1024))
        self.assertEqual(layer.w_down.shape, (1024, 3072))
