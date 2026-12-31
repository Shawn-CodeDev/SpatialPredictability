import ast
import tokenize
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from spatial.data import PANEL, RELATIONS, ROOT, read
from spatial.fit import crossfit, folds
from spatial.metrics import effects, geometry, holm, ranks, select


class MetricTests(unittest.TestCase):
    def test_tied_selection_splits_credit(self):
        x = np.array([[3, 3, 2, 1], [1, 1, 1, 1]])
        y = np.array([[0, 1, 1, 1], [1, 0, 0, 0]])
        np.testing.assert_equal(select(x, y), [0.5, 0.25])

    def test_rank_weights_prompts_equally(self):
        y = np.array([[1, 0, 0, 0], [0, 1, 1, 0], [1, 1, 1, 1]])
        x = np.array([[4, 4, 2, 1], [4, 1, 1, 3], [1, 2, 3, 4]])
        np.testing.assert_allclose(ranks(x, y), [2.5 / 3, 0])
        valid = np.ones_like(y, dtype=bool)
        valid[0, 1] = False
        np.testing.assert_equal(ranks(x, y, valid), [1, 0])

    def test_additive_time_effects(self):
        i, j = np.indices((7, 7))
        x = 0.05 * i + 0.1 * j
        np.testing.assert_allclose(effects(x[None]), [[0.25, 0.5, 0]], atol=1e-12)
        np.testing.assert_allclose(effects((x + 0.03 * np.eye(7))[None]), [[0.25, 0.5, 0.03]])

    def test_direction_is_signed_and_missing_is_undefined(self):
        r = {
            "target": "a",
            "reference": "b",
            "direction": "above",
            "boxes": {"a": [[0, 0, 10, 10, 0.9]], "b": [[0, 20, 10, 30, 0.8]]},
        }
        np.testing.assert_allclose(geometry(r), [0.9, 0.9])
        r["direction"] = "below"
        np.testing.assert_allclose(geometry(r), [-0.9, 0.9])
        del r["boxes"]["a"]
        self.assertTrue(np.isnan(geometry(r)).all())

    def test_adjustment_preserves_order(self):
        self.assertEqual(holm({"c": 0.7, "a": 0.01, "b": 0.011}), {"a": 0.03, "b": 0.03, "c": 0.7})


class InputTests(unittest.TestCase):
    def test_inputs(self):
        pools = read(PANEL)
        additional = read(RELATIONS)
        self.assertEqual(len({p["prompt"] for p in pools}), 256)
        self.assertEqual(len({p["prompt"] for p in additional}), 64)
        for p in pools + additional:
            self.assertEqual(len(set(p["seeds"])), 4)
            self.assertTrue(all(isinstance(seed, int) for seed in p["seeds"]))

    def test_fold_isolation(self):
        rng = np.random.default_rng(31)
        x = rng.standard_normal((10, 4, 2, 3))
        y = np.tile([1, 0, 0, 0], (10, 1))
        fold = np.arange(len(y)) % 5
        original = crossfit(x, y, fold, "qk")
        for train, test in folds(fold):
            self.assertFalse(np.intersect1d(train, test).size)
            altered = y.copy()
            altered[test] = 1 - altered[test]
            changed = crossfit(x, altered, fold, "qk")
            np.testing.assert_equal(original[:, test], changed[:, test])

    def test_source(self):
        for directory in (ROOT / "spatial", Path(__file__).parent):
            for path in directory.rglob("*.py"):
                with path.open("rb") as f:
                    self.assertFalse(
                        any(t.type == tokenize.COMMENT for t in tokenize.tokenize(f.readline)),
                        str(path),
                    )
                for node in ast.walk(ast.parse(path.read_bytes())):
                    if isinstance(
                        node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        self.assertIsNone(ast.get_docstring(node), str(path))


@unittest.skipUnless(find_spec("torch"), "Requires PyTorch")
class AttentionTests(unittest.TestCase):
    def test_joint_mass(self):
        import torch

        from spatial.capture import compute_joint_text_attention

        torch.set_num_threads(1)
        queries = torch.zeros(2, 4, 3)
        weights, logits = compute_joint_text_attention(queries, queries, queries[:, :2], chunk=3)
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / 6))
        torch.testing.assert_close(logits, torch.zeros_like(logits))

    def test_direction_and_token_pooling(self):
        import torch

        from spatial.capture import head_scores, spatial_coordinate, spatial_stats

        torch.set_num_threads(1)
        u = spatial_coordinate(4, "right of")
        torch.testing.assert_close(u, -spatial_coordinate(4, "left of"))
        q = u.view(1, 4, 1)
        k = torch.tensor([[[1.0], [1.0], [-1.0]]])
        s = head_scores(q, k, [[0, 1], [2]], u)
        torch.testing.assert_close(s, torch.tensor([4.0]))
        a = torch.stack([(1 + u) / 2, (1 - u) / 2], dim=-1).unsqueeze(0)
        direct = spatial_stats(a, [[0], [1]], "right of")
        reverse = spatial_stats(a, [[1], [0]], "right of")
        torch.testing.assert_close(direct[:2], torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(reverse[:2], torch.tensor([-2.0, 2.0]))


if __name__ == "__main__":
    unittest.main()
