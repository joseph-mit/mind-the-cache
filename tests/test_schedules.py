"""CPU regression tests; run optional actual checkout comparison via launcher."""

import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mind_the_cache.benchmarks.extended import schedule_eval as ev
from mind_the_cache.benchmarks.extended import schedule_stats as st
from mind_the_cache.benchmarks.extended import schedule_utils as u
from mind_the_cache.benchmarks.extended.schedules import selection

ORIG = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    23,
    24,
    25,
    26,
    26,
    27,
    28,
    28,
    29,
    29,
    30,
    30,
    31,
    31,
    32,
    32,
    32,
    33,
    33,
    33,
    33,
    33,
    33,
    33,
    34,
]
ORIG256 = [1, 2, 4, 5, 7, 8, 10, 11, 12, 14, 15, 16, 17, 18, 18, 19, 19, 20, 20, 20]


def slow_oracle(groups, grid, seed, rep):
    # Independent scalar proximity recomputation and brute force farthest-point selection.
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    xy = [(i, j) for i in range(grid) for j in range(grid)]
    done = [rng.choice(xy)]
    for q in groups[1:]:
        pool = []
        for x in xy:
            if x in done:
                continue
            score = 0.0
            for y in done:
                dx = abs(x[0] - y[0])
                dy = abs(x[1] - y[1])
                d = dx * dx + dy * dy
                if dx <= 1 and dy <= 1 and d:
                    score += 1 / math.sqrt(d)
            pool.append((score, x))
        rng.shuffle(pool)
        pool.sort(key=lambda r: r[0], reverse=True)
        first = [x for p, x in pool if p >= 1]
        rest = [x for p, x in pool if p < 1]
        selected = []
        filtered = []
        while len(selected) < q and first:
            x = first.pop(0)
            if any(max(abs(x[0] - y[0]), abs(x[1] - y[1])) <= rep for y in selected):
                filtered.append(x)
            else:
                selected.append(x)
        rest.extend(filtered + first)
        missing = q - len(selected)
        if missing >= len(rest):
            selected.extend(rest)
        else:
            for _ in range(missing):
                if selected:
                    k = max(
                        range(len(rest)),
                        key=lambda i: min((rest[i][0] - y[0]) ** 2 + (rest[i][1] - y[1]) ** 2 for y in selected),
                    )
                else:
                    k = int(np_rng.randint(len(rest)))
                selected.append(rest.pop(k))
        done.extend(selected)
    return [i * grid + j for i, j in done]


class ScheduleTests(unittest.TestCase):
    def test_512(self):
        m = u.tail32(ORIG)
        self.assertEqual(m[:32], ORIG[:32])
        self.assertEqual(sum(ORIG[:32]), 512)
        self.assertEqual(m[32:], [32] * 16)
        self.assertEqual(u.counts(ORIG)["over_64"], list(range(41, 49)))
        self.assertEqual(u.counts(m)["max_rows"], 64)
        self.assertEqual(u.counts(m)["over_64"], [])

    def test_reuse(self):
        x, y = (u.counts(g) for g in u.REUSE.values())
        self.assertEqual((x["visits"], y["visits"]), (1659, 2352))
        self.assertEqual(x["allowed"], y["allowed"])
        self.assertEqual(x["allowed"], 64969)
        self.assertEqual(x["dense"], 68426)
        self.assertEqual(y["dense"], 68426)
        self.assertEqual(x["committed"], 237)

    def test_invalid_schedules(self):
        for g in ([2, 2], [1, 0, 3], [True, 3], [1, 2]):
            self.assertRaises(ValueError, u.groups_ok, g, 4)
        self.assertRaises(ValueError, u.groups_ok, ORIG, 1024, 64)

    def test_candidate_pool(self):
        a = u.pool(ORIG, u.tail32(ORIG), 41, 48)
        self.assertEqual(a, u.pool(ORIG, u.tail32(ORIG), 41, 48))
        self.assertEqual(len({tuple(v) for v in a.values()}), 48)
        for v in a.values():
            u.groups_ok(v, 1024, 64)

    def test_order_oracle(self):
        for g, grid, rep, seeds in [
            ([1, 2, 3, 4, 6], 4, 1, [1, 7, 41]),
            (ORIG256, 16, 2, [7, 41]),
            (ORIG, 32, 4, [41]),
        ]:
            for seed in seeds:
                x = u.lpd_order(g, grid, seed, rep)
                self.assertEqual(x, slow_oracle(g, grid, seed, rep))
                self.assertEqual(sorted(x), list(range(grid**2)))

    def test_same_seed(self):
        a = u.lpd_order(ORIG256, 16, 41, 2)
        self.assertEqual(a, u.lpd_order(ORIG256, 16, 41, 2))
        self.assertNotEqual(a, u.lpd_order(ORIG256, 16, 42, 2))

    def test_fixed_order_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "order.json"
            p.write_text(json.dumps([[0, 1, 2, 3], [1, 0, 3, 2]]))
            self.assertEqual(u.load_orders(p, 4, 2).shape, (2, 4))
            self.assertRaises(ValueError, u.load_orders, p, 4, 3)
            p.write_text(json.dumps([[0, 1, 2, 2]]))
            self.assertRaises(ValueError, u.load_orders, p, 4, 1)

    def test_predicted_buckets(self):
        rows = [
            dict(past=p, c=c, q=q, tile=32, status="complete", median_ms=float(u.row_tile(c + q)))
            for p, c, q in u.calibration_shapes()
        ]
        g = u.tail32(ORIG)
        v = u.predicted(g, rows, 32, 1)
        self.assertAlmostEqual(v, sum(u.row_tile(c + q) for p, c, q in u.shapes(g)))
        self.assertRaises(ValueError, u.predicted, g, [r for r in rows if r["c"] + r["q"] <= 32], 32)

    def test_equal_search_controls(self):
        a = u.pool(ORIG, u.tail32(ORIG), 41, 8)
        pred = {k: float(i + 1) for i, k in enumerate(a)}
        b = u.choose_screen(a, pred, 41)
        self.assertEqual(len(b["cost_guided"]), len(b["random_control"]))
        self.assertFalse(set(b["cost_guided"]) & set(b["random_control"]))
        self.assertFalse(set(b["uniform_control"]) & set(b["cost_guided"] + b["random_control"]))

    def test_frozen_budget(self):
        a = {
            "tail32": {"name": "tail32", "ms_image": 100.0, "fid": 10.0},
            "fast": {"name": "fast", "ms_image": 85.0, "fid": 11.0},
            "slow": {"name": "slow", "ms_image": 105.0, "fid": 8.0},
        }
        p = {"cost_guided": ["fast"], "random_control": ["slow"], "uniform_control": ["fast"], "all": list(a)}
        x = selection(a, p, [0.9, 1.0, 1.1])
        d = {(r["policy"], r["ratio"]): r["selected"] for r in x["decisions"]}
        self.assertEqual(d["all_screened", 0.9], "fast")
        self.assertEqual(d["all_screened", 1.0], "tail32")
        self.assertEqual(d["all_screened", 1.1], "slow")


class EvalTests(unittest.TestCase):
    def test_pixel_regression(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            x = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0, -2.0, 2.0], dtype=dtype)
            actual = ev.decoder_pixels(x).numpy()
            expected = np.round(np.clip(((x + 1) / 2).float().numpy() * 255, 0, 255)).astype(np.uint8)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual[0], 0)
            self.assertEqual(actual[2], 128)
            self.assertEqual(actual[4], 255)
        self.assertRaises(ValueError, ev.decoder_pixels, torch.tensor([float("nan")]))

    def test_labels(self):
        a = ev.labels_for(np.arange(50000), 50000)
        self.assertEqual(a.min(), 0)
        self.assertEqual(a.max(), 999)
        np.testing.assert_array_equal(np.bincount(a), np.full(1000, 50))

    def test_chunk_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "chunk.npz"
            protocol = {"images": 4, "chunk": 2, "resolution": 256, "batch": 1, "seed": 41, "arm": {"order": "fixed"}}
            o = np.stack([np.arange(256), np.arange(255, -1, -1)])
            ix = np.arange(2)
            kw = dict(
                features=np.zeros((2, 2048), dtype=np.float32),
                image_ids=ix,
                class_ids=ev.labels_for(ix, 4),
                seeds=41 + ix,
                orders=o,
                order_hashes=ev.order_hashes(o),
                protocol_hash=np.array(u.canonical_hash(protocol)),
            )
            ev.save_npz(p, **kw)
            ev.check_chunk(p, protocol, 0, o)
            kw["seeds"] = np.array([42, 42])
            ev.save_npz(p, **kw)
            self.assertRaises(ValueError, ev.check_chunk, p, protocol, 0, o)

    def test_pairing(self):
        a = {"arm": {"reader": "baseline", "tile": None, "order": "fixed"}}
        x = np.array(["a", "b"])
        st.verify_fid_pair(a, a, x, x)
        self.assertRaises(ValueError, st.verify_fid_pair, a, a, x, x[::-1])
        b = dict(a, seed=3)
        self.assertRaises(ValueError, st.verify_fid_pair, a, b, x, x)

    def test_analytic_fid(self):
        import torch

        f = st.FID.__new__(st.FID)
        f.t = torch
        f.mu = torch.zeros(2, dtype=torch.float64)
        f.cov = torch.eye(2, dtype=torch.float64)
        f.root = f.cov
        f.ref_trace = f.cov.trace()
        x = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
        self.assertAlmostEqual(f(x), 2 * (1 - math.sqrt(2 / 3)) ** 2, places=10)
        # Paired identical rows give exactly zero contrast for all draws.
        for i in range(4):
            ix = np.random.default_rng(np.random.SeedSequence([7, i])).integers(0, 4, 4)
            self.assertEqual(f(x[ix]) - f(x[ix]), 0.0)

    def test_resumable_paired_bootstrap(self):
        import torch

        class FakeFID:
            calls = 0
            fail_at = None

            def __init__(self, *a):
                self.t = torch

            def __call__(self, x):
                FakeFID.calls += 1
                if FakeFID.fail_at == FakeFID.calls:
                    raise RuntimeError("simulated interruption")
                return float(x.square().mean())

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = root / "reference"
            ref.write_bytes(b"synthetic")
            order = np.stack([np.roll(np.arange(256), i) for i in range(4)])
            for name in ("a", "b"):
                folder = root / name
                folder.mkdir()
                protocol = dict(
                    images=4,
                    chunk=2,
                    resolution=256,
                    batch=1,
                    seed=41,
                    arm={"name": name, "order": "fixed"},
                    reference_stats_sha256=u.digest(ref),
                )
                u.write(folder / "protocol.json", protocol)
                ph = u.canonical_hash(protocol)
                files = []
                for lo in (0, 2):
                    ix = np.arange(lo, lo + 2)
                    path = folder / f"features_{lo:07d}.npz"
                    x = np.repeat((ix + 1)[:, None], 2048, axis=1).astype(np.float32)
                    o = order[ix]
                    ev.save_npz(
                        path,
                        features=x,
                        image_ids=ix,
                        class_ids=ev.labels_for(ix, 4),
                        seeds=41 + ix,
                        orders=o,
                        order_hashes=ev.order_hashes(o),
                        protocol_hash=np.array(ph),
                    )
                    files.append(path.name)
                u.write(folder / "complete.json", dict(complete=True, protocol_hash=ph, feature_files=files))
            with patch.object(st, "FID", FakeFID):
                FakeFID.fail_at = 13
                self.assertRaises(RuntimeError, st.draws_for, root / "a", ref, "cpu", 20, 2026)
                with np.load(root / "a/bootstrap.npz") as z:
                    self.assertEqual(len(z["draws"]), 10)
                FakeFID.fail_at = None
                a = st.draws_for(root / "a", ref, "cpu", 20, 2026)
                b = st.draws_for(root / "b", ref, "cpu", 20, 2026)
                self.assertEqual(a[2], b[2])
                np.testing.assert_array_equal(a[3] - b[3], np.zeros(20))
                self.assertEqual(st.ci(a[3] - b[3]), [0.0, 0.0])
                self.assertRaises(ValueError, st.draws_for, root / "a", ref, "cpu", 20, 2027)

    def test_latency_pairs(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            arms = [{"name": "a", "order": "fixed"}, {"name": "b", "order": "fixed"}]
            protocol = {"blocks": 3, "arms": arms}
            u.write(p / "timing_protocol.json", protocol)
            rows = []
            for i in range(3):
                for name, ms in [("a", 10 + i), ("b", 8 + i)]:
                    rows.append(dict(name=name, block=i, ms_image=ms, seed=i, class_ids=[i], order_hashes=["same"]))
            r = dict(
                complete=True,
                protocol_hash=u.canonical_hash(protocol),
                failures={},
                gates={k: {"passed": True} for k in ["a", "b"]},
                rows=rows,
                medians={"a": 11, "b": 9},
            )
            u.write(p / "timing.json", r)
            _, points, contr = st.timing_stats(p, ["a", "b"], 100, 41)
            self.assertEqual(contr[0]["delta_ms_image"], -2)
            self.assertEqual(contr[0]["delta_ms_ci"], [-2, -2])
            rows[1]["order_hashes"] = ["different"]
            u.write(p / "timing.json", r)
            self.assertRaises(ValueError, st.timing_stats, p, ["a", "b"], 100, 41)


class EnvelopeGateTests(unittest.TestCase):
    """FP32-envelope gate decisions with a fake engine; the GPU replay itself needs CUDA."""

    def setUp(self):
        import torch

        self.t = torch

    def stats(self, scale):
        return {k: scale for k in ev.GATED_STATS}

    def engine(self, candidate_scale, accepted_scales, deterministic=True, fail=()):
        t = self.t
        e = ev.Engine.__new__(ev.Engine)
        e.t = t
        e.n = 4
        calls = []
        ids = t.tensor([[1, 2, 3, 0]])
        flip = [0]

        def sample(arm, labels, orders):
            flip[0] += 1
            return ids if deterministic or arm["reader"] == "baseline" or flip[0] % 2 else ids + 1

        def replay(groups, labels, orders, forced, impl, layout, tile, bf16, ref=None):
            calls.append((impl, layout, tile, bf16))
            if ref is None:
                return {"steps": [], "cache": {}}
            if impl in fail:
                raise RuntimeError("unsupported shape")
            if impl in ("query_buffer_triton", "fused_query"):
                calls.append("candidate")
                n = sum(c == "candidate" for c in calls) - 1
                return self.stats(candidate_scale[n] if isinstance(candidate_scale, list) else candidate_scale)
            name = next(n for n, i, l in ev.ACCEPTED if (i, l) == (impl, layout))
            return self.stats(accepted_scales[name])

        e.sample = sample
        e.replay = replay
        e.check_tokens = lambda *a: None
        e.check_image = lambda *a: None
        e.decode = lambda x: x
        return e, calls

    def gate(self, e, reader="query_buffer_triton"):
        t = self.t
        arm = dict(name="x", groups=[1, 1, 2], reader=reader, tile=32 if reader != "baseline" else None, order="lpd")
        with (
            patch.object(t, "autocast", lambda *a, **k: __import__("contextlib").nullcontext()),
            patch.object(t.cuda, "empty_cache", lambda: None),
        ):
            return e.gate(arm, [(t.tensor([3]), t.tensor([[0, 1, 2, 3]]))] * ev.GATE_REPLICATES, 7)

    def test_passes_within_slack_of_worst_accepted(self):
        acc = {n: 1.0 for n, _, _ in ev.ACCEPTED}
        acc["split_cq_qq_triton"] = 2.0
        e, calls = self.engine(2.09, acc)
        g = self.gate(e)
        self.assertTrue(g["passed"])
        self.assertAlmostEqual(g["envelope_ratio"], 2.09 / 2.0)
        self.assertEqual(calls[0], ("baseline", "indexed", None, False))  # FP32 reference first
        self.assertIn(("query_buffer_triton", "consecutive", 32, True), calls)

    def test_fails_beyond_slack(self):
        e, _ = self.engine(1.06, {n: 1.0 for n, _, _ in ev.ACCEPTED})
        g = self.gate(e)
        self.assertFalse(g["passed"])
        self.assertGreater(g["envelope_ratio"], ev.GATE_SLACK)

    def test_unsupported_accepted_runs_are_recorded_not_used(self):
        acc = {n: 1.0 for n, _, _ in ev.ACCEPTED}
        acc["split_cq_qq_triton"] = 50.0
        e, _ = self.engine(1.5, acc, fail=("split_cq_qq_triton",))
        g = self.gate(e)
        self.assertFalse(g["passed"])
        self.assertIn("error", g["replicates"][0]["accepted_runs"]["split_cq_qq_triton"])
        self.assertNotIn("split_cq_qq_triton", g["accepted_used"])

    def test_failed_bf16_baseline_is_fatal(self):
        e, _ = self.engine(1.0, {n: 1.0 for n, _, _ in ev.ACCEPTED}, fail=("baseline",))
        with self.assertRaises(RuntimeError):
            self.gate(e)

    def test_nondeterministic_candidate_fails(self):
        e, _ = self.engine(1.0, {n: 1.0 for n, _, _ in ev.ACCEPTED}, deterministic=False)
        g = self.gate(e)
        self.assertFalse(g["passed"])
        self.assertFalse(g["stochastic_repeat_equal"])

    def test_baseline_arm_is_the_accepted_reference(self):
        e, calls = self.engine(9.0, {n: 1.0 for n, _, _ in ev.ACCEPTED})
        g = self.gate(e, "baseline")
        self.assertTrue(g["passed"])
        self.assertEqual(g["envelope_ratio"], 1.0)
        self.assertFalse(any(c[0] == "query_buffer_triton" for c in calls))

    def test_cfg_amplified_guided_error_within_envelope_passes(self):
        # The L40S pilot failure mode: guided error ~1.6 but no worse than BF16 PyTorch's own.
        acc = {n: 1.0 for n, _, _ in ev.ACCEPTED}
        e, _ = self.engine(1.0, acc)
        g = self.gate(e)
        self.assertTrue(g["passed"])

    def test_worst_replicate_decides(self):
        acc = {n: 1.0 for n, _, _ in ev.ACCEPTED}
        e, _ = self.engine([1.0, 1.06, 1.0], acc)
        g = self.gate(e)
        self.assertFalse(g["passed"])
        self.assertEqual(len(g["ratios"]), ev.GATE_REPLICATES)
        self.assertAlmostEqual(g["envelope_ratio"], 1.06)
        e, _ = self.engine([1.04, 1.02, 1.0], acc)
        self.assertTrue(self.gate(e)["passed"])

    def test_error_statistics(self):
        t = self.t
        ref = t.zeros(10000)
        cur = ref.clone()
        cur[-1] = 5.0
        cur[:10] = 1.0
        s = ev.err_stats(t, cur, ref)
        self.assertEqual(s["max"], 5.0)
        self.assertAlmostEqual(s["mean"], 15 / 10000)
        self.assertGreater(s["p999"], 0.0)
        with self.assertRaises(RuntimeError):
            ev.err_stats(t, cur, t.zeros(9))
        steps = [{k: {"mean": m, "p999": 2 * m, "max": 3 * m} for k in ev.BRANCHES} for m in (1.0, 3.0)]
        out = ev.summarize(steps, [{"mean": 1.0, "p999": 4.0, "max": 5.0}, {"mean": 3.0, "p999": 2.0, "max": 9.0}])
        self.assertEqual(out["guided_mean"], 2.0)
        self.assertEqual(out["guided_p999"], 4.0)
        self.assertEqual(out["cache_p999"], 4.0)
        self.assertEqual(out["cache_max"], 9.0)


if __name__ == "__main__":
    unittest.main()
