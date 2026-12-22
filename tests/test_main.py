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
        result = subprocess.run(
            [sys.executable, "-m", "tensora.main"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("Tokens: [785, 6722, 315, 9625, 374]\n", result.stdout)
        self.assertIn("Token count: 5\n", result.stdout)
        self.assertIn("Decoded: The capital of France is\n", result.stdout)
        self.assertIn("Vocabulary size: 151669\n", result.stdout)
        report, lookup = result.stdout.split("\nEmbedding lookup:\n", 1)
        self.assertEqual(
            report.split("Model weights:\n", 1)[1].splitlines(),
            [
                "Embedding: (151936, 1024)",
                "Total layers: 28",
                "Output norm: (1024,)",
                "LM head: (151936, 1024)",
                "",
                "First layer:",
                "Wq: (2048, 1024)",
                "Wk: (1024, 1024)",
                "Wv: (1024, 1024)",
                "",
                "Weight tying: True",
            ],
        )
        self.assertTrue(
            lookup.startswith(
                "Tokens: [785, 6722, 315, 9625, 374]\n"
                "Hidden shape: (5, 1024)\n"
                "Data type: float32\n"
                "First 5 values: ["
            )
        )

    def test_first_layer_dimensions(self):
        from tensora.gguf_file import GgufFile
        from tensora.model import LayerWeights, ModelConfig

        path = Path(__file__).resolve().parents[1] / "models" / "Qwen3-0.6B-Q8_0.gguf"
        gguf = GgufFile(str(path))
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
