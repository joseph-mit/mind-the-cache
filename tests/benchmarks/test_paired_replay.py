"""CPU checks for the paired-replay helpers; no CUDA, Triton or weights needed."""
import unittest

import torch

import mind_the_cache.benchmarks.paired_replay as s


class PairedReplayTests(unittest.TestCase):
    def test_step_bounds(self):
        self.assertEqual(s.step_bounds([1, 3, 2]), [(0, 1), (1, 4), (4, 6)])

    def test_compare_splits_context_and_query_rows(self):
        ref = torch.zeros(1, 2, 5, 4)
        out = ref.clone()
        out[0, 0, 1, 0] = 0.5     # context row
        out[0, 1, 4, 2] = -2.0    # query row
        r = s.compare(out, ref, n_ctx=2)
        self.assertEqual(r["max"], 2.0)
        self.assertEqual(r["ctx_max"], 0.5)
        self.assertEqual(r["qry_max"], 2.0)
        self.assertAlmostEqual(r["sum"], 2.5)
        self.assertEqual(r["nonfinite"], 0)

    def test_reference_matches_masked_softmax(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 2, 3, 8) for _ in range(3))
        mask = torch.zeros(3, 3)
        mask[0, 2] = float("-inf")
        got = s.fp32_reference(q, k, v, mask)
        want = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)

    def test_agg_worst_case(self):
        a = s.Agg()
        a.add("x", {"n": 2, "sum": 1.0, "max": 0.6, "p999": 0.5, "min_cos": 0.99, "ctx_max": 0.1,
                    "qry_max": 0.6, "ctx_min_cos": 0.999, "qry_min_cos": 0.99, "nonfinite": 0})
        a.add("x", {"n": 2, "sum": 3.0, "max": 0.2, "p999": 0.7, "min_cos": 0.995, "ctx_max": 0.2,
                    "qry_max": 0.1, "ctx_min_cos": 0.9, "qry_min_cos": 0.999, "nonfinite": 1})
        t = a.table()["x"]
        self.assertEqual((t["max"], t["p999"], t["min_cos"], t["ctx_min_cos"]), (0.6, 0.7, 0.99, 0.9))
        self.assertEqual((t["mean"], t["calls"], t["nonfinite"]), (1.0, 2, 1))


class SharedHelperTests(unittest.TestCase):
    def test_block_causal_mask_includes_the_class_row(self):
        from mind_the_cache.model.mask import block_causal_mask
        m = block_causal_mask([2, 1])
        allowed = (m == 0).int().tolist()
        self.assertEqual(allowed, [[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 1]])

    def test_interpolate_identity_size(self):
        from mind_the_cache.evaluation import interpolate_pos_embed
        class M: pos_embed = torch.zeros(1, 1 + 16, 4)
        sd = {"pos_embed": torch.randn(1, 1 + 16, 4)}
        torch.testing.assert_close(interpolate_pos_embed(sd, M), sd["pos_embed"])


if __name__ == "__main__":
    unittest.main()
