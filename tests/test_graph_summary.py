import importlib.util
import json
import pathlib
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from mind_the_cache.benchmarks.extended import graph_summary

p = pathlib.Path(graph_summary.__file__)
s = importlib.util.spec_from_file_location("summary", p)
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name) / "trace.sqlite"
        with sqlite3.connect(self.path) as c:
            c.executescript(
                """CREATE TABLE StringIds(id INTEGER,value TEXT); INSERT INTO StringIds VALUES(1,'cudaLaunchKernel'),(2,'cudaDeviceSynchronize'),(3,'cudaGraphLaunch'); CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,text TEXT,textId INTEGER); INSERT INTO NVTX_EVENTS VALUES(0,100,'request/ordinary/0',NULL),(0,50,'sampler',NULL),(50,70,'decode',NULL),(70,100,'benchmark_sync',NULL); CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,graphNodeId INTEGER); INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(10,40,0),(30,60,0),(80,90,0); CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER); INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,5,1),(20,30,2),(51,55,1),(70,99,2);"""
            )

    def sql(self, stmt):
        with sqlite3.connect(self.path) as c:
            c.executescript(stmt)

    def test_union(self):
        self.assertEqual(m.union_ns([(0, 10), (5, 12), (20, 25), (25, 30)]), 22)

    def test_trace(self):
        r = m.trace(self.path, "ordinary", 1)["requests"][0]
        self.assertEqual(r["gpu_busy_pct"], 60)
        self.assertEqual(r["kernel_count"], 3)
        self.assertEqual(r["runtime"]["sampler_sync"]["count"], 1)
        self.assertEqual(r["runtime"]["benchmark_sync"]["count"], 1)
        self.assertEqual(r["runtime"]["kernel_launch"]["count"], 2)

    def test_missing_activity(self):
        self.sql("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL")
        self.assertRaises(ValueError, m.trace, self.path, "ordinary", 1)

    def test_missing_runtime(self):
        self.sql("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME")
        self.assertRaises(ValueError, m.trace, self.path, "ordinary", 1)

    def test_missing_decode(self):
        self.sql("DELETE FROM NVTX_EVENTS WHERE text='decode'")
        self.assertRaises(ValueError, m.trace, self.path, "ordinary", 1)

    def test_missing_boundary_sync(self):
        self.sql("DELETE FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start=70")
        self.assertRaises(ValueError, m.trace, self.path, "ordinary", 1)

    def test_wrong_mode_or_count(self):
        self.assertRaises(ValueError, m.trace, self.path, "compile", 1)
        self.assertRaises(ValueError, m.trace, self.path, "ordinary", 2)

    def test_graph_distinction(self):
        self.sql(
            "UPDATE NVTX_EVENTS SET text='request/whole_graph/0' WHERE text LIKE 'request/%'; UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET nameId=3 WHERE start=1; UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=42 WHERE start=10;"
        )
        r = m.trace(self.path, "whole_graph", 1)["requests"][0]
        self.assertEqual(r["runtime"]["graph_launch"]["count"], 1)
        self.assertEqual(r["runtime"]["kernel_launch"]["count"], 1)

    def test_graph_missing_launch(self):
        self.sql("UPDATE NVTX_EVENTS SET text='request/whole_graph/0' WHERE text LIKE 'request/%'")
        self.assertRaises(ValueError, m.trace, self.path, "whole_graph", 1)

    def test_graph_without_device_evidence(self):
        self.sql(
            "UPDATE NVTX_EVENTS SET text='request/whole_graph/0' WHERE text LIKE 'request/%'; UPDATE CUPTI_ACTIVITY_KIND_RUNTIME SET nameId=3 WHERE start=1;"
        )
        self.assertRaises(ValueError, m.trace, self.path, "whole_graph", 1)

    def test_amortization(self):
        self.assertEqual(m.break_even(1, 3), 334)
        self.assertEqual(m.break_even(-1, 2), 0)
        self.assertIsNone(m.break_even(1, 0))
        self.assertIsNone(m.break_even(1, -1))

    def test_summary_campaign(self):
        out = pathlib.Path(self.temp.name) / "out"
        (out / "timing").mkdir(parents=True)
        for c in range(2):
            for i, mode in enumerate(m.MODES):
                d = {
                    "status": "complete",
                    "mode": mode,
                    "campaign": c,
                    "autocast_cache_enabled": mode == "ordinary_normal",
                    "gpu": "H20",
                    "torch": "test",
                    "cuda": "test",
                    "batch": 1,
                    "steps": 20,
                    "cfg": 4.8,
                    "seed": 41 + c,
                    "groups": [1],
                    "blocks": 2,
                    "warmups": 1,
                    "source_commit": "test",
                    "source_sha256": {},
                    "assets": {},
                    "execution_setup_s": i,
                    "peak_allocated_bytes": 100,
                    "timings": [
                        {"block": b, "wall_ms": 100 - i * 5 + c, "sampler_gpu_span_ms": 50, "decode_gpu_span_ms": 20}
                        for b in range(2)
                    ],
                }
                (out / "timing" / f"{c}_{mode}.json").write_text(json.dumps(d))
        cmd = [sys.executable, str(p), "--out", str(out), "--campaigns", "2", "--bootstrap", "100", "--no-profile"]
        subprocess.run(cmd, check=True, capture_output=True)
        data = json.loads((out / "summary.json").read_text())
        self.assertEqual(data["contrasts"]["ordinary_normal__prepared"]["saving_ms_per_image"], 10)
        self.assertEqual(data["contrasts"]["ordinary_normal__prepared"]["break_even_requests"], 200)
        self.assertTrue((out / "execution_latency.pdf").exists())
        self.assertNotEqual(subprocess.run(cmd[:-1], capture_output=True).returncode, 0)


class StochasticTests(unittest.TestCase):
    def setUp(self):
        q = p.with_name("graph_request.py")
        spec = importlib.util.spec_from_file_location("request", q)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.inputs = [("A", "X"), ("B", "Y")]

    def test_independent_perturbations(self):
        calls = []
        entries = []

        def sample(l, o, s):
            calls.append((l, o, s))
            return l, o, s

        self.mod.stochastic_gate(sample, lambda a, b: a == b, self.inputs, 41, entries.append)
        self.assertEqual(
            calls,
            [
                ("A", "X", 41),
                ("B", "X", 41),
                ("A", "X", 41),
                ("A", "Y", 41),
                ("A", "X", 41),
                ("A", "X", 100041),
                ("A", "X", 41),
            ],
        )
        self.assertTrue(all(e["changed"] and e["anchor_repeat_equal"] for e in entries))

    def test_stale_class(self):
        self.assertRaises(
            RuntimeError,
            self.mod.stochastic_gate,
            lambda l, o, s: (o, s),
            lambda a, b: a == b,
            self.inputs,
            41,
            lambda e: None,
        )

    def test_stale_order(self):
        self.assertRaises(
            RuntimeError,
            self.mod.stochastic_gate,
            lambda l, o, s: (l, s),
            lambda a, b: a == b,
            self.inputs,
            41,
            lambda e: None,
        )

    def test_stale_seed(self):
        self.assertRaises(
            RuntimeError,
            self.mod.stochastic_gate,
            lambda l, o, s: (l, o),
            lambda a, b: a == b,
            self.inputs,
            41,
            lambda e: None,
        )

    def test_state_contamination(self):
        counter = iter(range(10))
        self.assertRaises(
            RuntimeError,
            self.mod.stochastic_gate,
            lambda l, o, s: (l, o, s, next(counter)),
            lambda a, b: a == b,
            self.inputs,
            41,
            lambda e: None,
        )


class FixedReplayTests(unittest.TestCase):
    def test_cache_logit_token_gate(self):
        import torch

        q = p.with_name("graph_request.py")
        spec = importlib.util.spec_from_file_location("request", q)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ids = torch.tensor([1, 2])
        log = [torch.zeros(2)]
        cache = [torch.zeros(2), torch.zeros(2)]

        def gate(actual=ids, logs=log, caches=cache):
            return mod.fixed_replay_gate(torch, actual, ids, logs, log, caches, cache, 1, 0.15, 0.02)

        self.assertTrue(gate()["passed"])
        self.assertFalse(gate(caches=[torch.ones(2), cache[1]])["passed"])
        self.assertFalse(gate(logs=[torch.ones(2)])["passed"])
        self.assertFalse(gate(actual=torch.tensor([2, 1]))["passed"])
        self.assertRaises(RuntimeError, gate, caches=[])
        self.assertRaises(RuntimeError, gate, logs=[torch.full((2,), float("nan"))])


class EnvelopeGateTests(unittest.TestCase):
    """FP32-envelope gate (the fixed-token study) on synthetic CPU traces."""

    def setUp(self):
        import torch

        self.t = torch
        q = p.with_name("graph_request.py")
        spec = importlib.util.spec_from_file_location("request", q)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        g = torch.Generator().manual_seed(0)
        self.ref = {
            "steps": [{k: torch.randn(1, 3, 16, generator=g) for k in self.mod.BRANCHES} for _ in range(2)],
            "cache": [torch.randn(2, 2, 2, 2, 4, generator=g) for _ in range(2)],
        }

    def noisy(self, scale, seed):
        g = self.t.Generator().manual_seed(seed)
        return {
            "steps": [
                {k: v + scale * self.t.randn(v.shape, generator=g) for k, v in d.items()} for d in self.ref["steps"]
            ],
            "cache": [c + scale * self.t.randn(c.shape, generator=g) for c in self.ref["cache"]],
        }

    def accepted(self, scale, fail=()):
        return {
            n: (
                {"error": "unsupported"}
                if n in fail
                else self.mod.trace_stats(self.t, self.noisy(scale, i + 1), self.ref)
            )
            for i, (n, _, _) in enumerate(self.mod.ACCEPTED)
        }

    def gate(self, cand_scale, acc, actual=None):
        ids = self.t.tensor([[1, 2, 3]])
        stats = self.mod.trace_stats(self.t, self.noisy(cand_scale, 99), self.ref)
        return self.mod.envelope_gate(self.t, ids if actual is None else actual, ids, stats, acc)

    def test_same_rounding_scale_passes(self):
        r = self.gate(0.01, self.accepted(0.01))
        self.assertLessEqual(r["envelope_ratio"], 1.2)

    def test_cfg_amplified_but_in_envelope_passes(self):
        # Large absolute errors (like guided 0.5-0.75 under CFG) pass when BF16 PyTorch shows the same.
        r = self.gate(0.5, self.accepted(0.6))
        self.assertTrue(r["passed"])
        self.assertGreater(r["candidate"]["guided_max"], 0.15)

    def test_beyond_envelope_fails(self):
        r = self.gate(0.05, self.accepted(0.01))
        self.assertFalse(r["passed"])
        self.assertGreater(r["envelope_ratio"], self.mod.GATE_SLACK)

    def test_changed_tokens_fail(self):
        r = self.gate(0.01, self.accepted(0.05), actual=self.t.tensor([[1, 2, 4]]))
        self.assertFalse(r["passed"])
        self.assertFalse(r["fixed_tokens_equal"])

    def test_unsupported_accepted_runs_recorded(self):
        r = self.gate(0.01, self.accepted(0.05, fail=("split_cq_qq_triton",)))
        self.assertIn("split_cq_qq_triton", r["accepted_errors"])
        self.assertNotIn("split_cq_qq_triton", r["accepted_used"])

    def test_missing_bf16_reference_is_fatal(self):
        self.assertRaises(RuntimeError, self.gate, 0.01, self.accepted(0.01, fail=("baseline_bf16",)))

    def test_trace_shape_and_length_checks(self):
        bad = self.noisy(0.01, 1)
        bad["steps"] = bad["steps"][:1]
        self.assertRaises(RuntimeError, self.mod.trace_stats, self.t, bad, self.ref)
        bad = self.noisy(0.01, 1)
        bad["cache"][0] = bad["cache"][0][:1]
        self.assertRaises(RuntimeError, self.mod.trace_stats, self.t, bad, self.ref)

    def test_pooled_equals_one_batch(self):
        # Pooling single-image requests per step gives the statistics of one batch holding them all.
        a, b = self.noisy(0.1, 1), self.noisy(0.1, 2)
        pooled = self.mod.pooled_stats(
            self.t, [self.mod.err_trace(self.t, a, self.ref), self.mod.err_trace(self.t, b, self.ref)]
        )
        cat = lambda x, y: {
            "steps": [{k: self.t.cat([u[k], v[k]]) for k in self.mod.BRANCHES} for u, v in zip(x["steps"], y["steps"])],
            "cache": [self.t.cat([u, v]) for u, v in zip(x["cache"], y["cache"])],
        }
        batch = self.mod.trace_stats(self.t, cat(a, b), cat(self.ref, self.ref))
        for k in self.mod.GATED_STATS:
            self.assertAlmostEqual(pooled[k], batch[k], places=6)

    def test_gate_constants_match_fixed_replay(self):
        self.assertEqual((self.mod.GATE_POOL, self.mod.GATE_REPLICATES, self.mod.GATE_SLACK), (8, 3, 1.05))

    def test_aggregation_matches_fixed_replay(self):
        s = self.mod.trace_stats(self.t, self.ref, self.ref)
        self.assertTrue(all(s[k] == 0 for k in self.mod.GATED_STATS))


if __name__ == "__main__":
    unittest.main()
