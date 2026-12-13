"""Pixel rounding, schedule naming, seeded orders and joint resampling."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from mind_the_cache.benchmarks.extended import pareto
from mind_the_cache.benchmarks.extended.pareto import (
    ARMS,
    cfg_tag,
    check_other_cfgs,
    chunk_paths,
    config_name,
    decoded_to_uint8,
    fid_path,
    gate_path,
    protocol_path,
    timing_path,
)

try:
    import numpy as np
    import torch
except ImportError:  # pragma: no cover
    np = torch = None
try:
    import scipy  # noqa: F401  (benchmarks/extended/lpd_order.py needs it)
except ImportError:  # pragma: no cover
    scipy = None


def engine_pixels(x):
    return np.stack([np.rint(np.clip(((v + 1) / 2).float().numpy() * 255, 0, 255)).astype(np.uint8) for v in x.cpu()])


class PixelTests(unittest.TestCase):
    def compare(self, x):
        expected = engine_pixels(x)
        actual = decoded_to_uint8(x).numpy()
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, expected)
        return expected

    def test_every_bf16_value_matches_engine(self):
        # Under autocast the VQ decoder returns BF16, so this covers every possible input.
        values = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        values = values[torch.isfinite(values)]
        per_image = 3 * 8 * 8
        pad = (-len(values)) % per_image
        x = torch.cat((values, values[:pad])).reshape(-1, 3, 8, 8)
        # The largest finite BF16 inputs saturate when scaled by 255 before clipping.
        with np.errstate(over="ignore"):
            expected = self.compare(x)
        self.assertEqual((expected.min(), expected.max()), (0, 255))

    def test_float32_values_match_engine(self):
        g = torch.Generator().manual_seed(0)
        x = torch.rand((64, 3, 16, 16), generator=g) * 2.6 - 1.3
        x[0, 0, 0, :5] = torch.tensor([-1.0, 0.0, 1.0, -1.0000001, 1.0000001])
        self.compare(x)

    def test_old_conversion_would_have_failed(self):
        x = torch.linspace(-1, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)
        old = (x.float() * 255).clamp(0, 255).round().byte().numpy()
        self.assertFalse(np.array_equal(old, engine_pixels(x)))
        self.assertEqual(int(decoded_to_uint8(torch.tensor([-1.0, 0.0, 1.0])).tolist()[1]), 128)


class NamingTests(unittest.TestCase):
    def test_cfg_tags(self):
        self.assertEqual(cfg_tag(4.8), "cfg4.8")
        self.assertEqual(cfg_tag(5.4), "cfg5.4")
        self.assertEqual(cfg_tag(1), "cfg1")
        for bad in (0, -1, float("nan"), float("inf"), 4.8000000001, 1e-9):
            with self.assertRaises(ValueError):
                cfg_tag(bad)

    def test_every_output_name_carries_steps_and_cfg(self):
        d = Path("/x")
        names = [
            protocol_path(d, "fid", 4.8),
            timing_path(d, 32, 4.8),
            fid_path(d, 32, 4.8),
            gate_path(d, "timing", 32, 4.8),
            *chunk_paths(d, 32, 4.8, "released", 0),
        ]
        for p in names:
            self.assertIn("cfg4.8", p.name)
        for p in names[1:]:
            self.assertIn("32", p.name)
        other = [timing_path(d, 32, 5.4), fid_path(d, 32, 5.4), *chunk_paths(d, 32, 5.4, "released", 0)]
        self.assertFalse({p.name for p in names} & {p.name for p in other})
        self.assertEqual(config_name(32, 5.4, "HH-masked"), "32:cfg5.4:HH-masked")

    def test_driver_requires_cfg_and_refuses_mixed_directories(self):
        base = ["fid", "--checkpoint", "c", "--tokenizer", "t", "--orders-dir", "o", "--out", "x"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pareto.parse(base)
        self.assertEqual(pareto.parse(base + ["--cfg", "5.4"]).cfg, 5.4)
        with TemporaryDirectory() as tmp:
            pareto.write(protocol_path(tmp, "timing", 4.8), dict(cfg=4.8, phase="timing"))
            check_other_cfgs(tmp, 4.8)
            with self.assertRaises(RuntimeError):
                check_other_cfgs(tmp, 5.4)


class OrderTests(unittest.TestCase):
    def test_check_rows(self):
        from mind_the_cache.benchmarks.extended.pareto_orders import check_rows

        good = [list(range(256)), list(reversed(range(256)))]
        self.assertEqual(check_rows(good, 2), [])
        self.assertTrue(check_rows(good, 3))
        self.assertTrue(check_rows([list(range(255)) + [0]], 1))
        self.assertTrue(check_rows([list(range(255))], 1))

    @unittest.skipIf(scipy is None or np is None, "benchmarks/extended/lpd_order.py needs numpy and scipy")
    def test_generation_is_seeded_valid_and_manifested(self):
        from mind_the_cache.benchmarks.extended import pareto_orders as po

        for steps in (16, 24):
            a = po.generate_orders(steps, 3, 7, 1)
            self.assertEqual(a, po.generate_orders(steps, 3, 7, 1))
            self.assertNotEqual(a, po.generate_orders(steps, 3, 8, 1))
            self.assertEqual(po.check_rows(a, 3), [])
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            po.main(["generate", "--orders-dir", tmp, "--steps", "16", "--count", "4", "--workers", "1"])
            path = po.order_path(tmp, 16)
            report = po.validate_file(path, 16, 4)
            self.assertEqual(report["problems"], [])
            self.assertEqual(report["generated"]["group_sizes"], po.group_sizes(16))
            self.assertTrue(po.validate_file(path, 16, 5)["problems"])
            rows = json.loads(path.read_text())
            rows[0] = rows[1]
            path.write_text(json.dumps(rows))
            self.assertIn("file differs from its generation manifest", po.validate_file(path, 16, 4)["problems"])
            with self.assertRaises(SystemExit):
                po.main(["validate", "--orders-dir", tmp, "--need", "16=4", "24=1"])


class ComparisonTests(unittest.TestCase):
    """Synthetic numbers shaped like the report question (242 ms released-20 vs 248 ms optimized-32)."""

    def setUp(self):
        def row(steps, arm, ms, fid):
            return dict(name=f"{steps}:cfg4.8:{arm}", steps=steps, cfg=4.8, arm=arm, ms=ms, fid=fid)

        self.r20, self.r32 = row(20, "released", 242.0, 3.0), row(32, "released", 390.0, 2.5)
        self.o20, self.o32 = row(20, "HH-masked", 150.0, 3.02), row(32, "HH-masked", 248.0, 2.5)
        self.rows = [self.r20, self.r32, self.o20, self.o32]

        def c(ref, alt, fid_ci, ms_ci):
            return dict(
                reference=ref["name"],
                alternative=alt["name"],
                delta_fid=alt["fid"] - ref["fid"],
                delta_fid_ci=fid_ci,
                delta_ms=alt["ms"] - ref["ms"],
                delta_ms_ci=ms_ci,
            )

        self.stats = dict(
            contrasts=[
                c(self.r20, self.o20, [-0.03, 0.07], [-95.0, -89.0]),
                c(self.r20, self.o32, [-0.6, -0.4], [4.0, 8.0]),
                c(self.r32, self.o20, [0.4, 0.64], [-243.0, -237.0]),
                c(self.o32, self.r32, [-0.05, 0.05], [139.0, 145.0]),
            ]
        )

    def test_headline_reports_released_20_vs_optimized_32(self):
        from mind_the_cache.benchmarks.extended import pareto_plot

        (h,) = pareto_plot.headline(self.stats, self.rows)
        self.assertEqual((h["released"], h["optimized"]), ("20:cfg4.8:released", "32:cfg4.8:HH-masked"))
        self.assertEqual((h["fid"], h["latency"]), ("better", "slower"))
        self.assertAlmostEqual(h["delta_ms"], 6.0)

    def test_same_fid_uses_the_paired_interval_and_margin(self):
        from mind_the_cache.benchmarks.extended import pareto_plot

        loose = {c["released"]: c for c in pareto_plot.comparisons(self.stats, self.rows, 0.1)}["20:cfg4.8:released"]
        # Point estimates skip optimized-20 (3.02 > 3.00) and pick a slower point...
        self.assertEqual(loose["within_fid_budget_point_estimate"]["name"], "32:cfg4.8:HH-masked")
        self.assertLess(loose["point_estimate_ms_saved"], 0)
        # ...while the interval shows optimized-20 is at most 0.07 worse, within the 0.1 margin.
        self.assertEqual(loose["fid_match"]["name"], "20:cfg4.8:HH-masked")
        self.assertAlmostEqual(loose["fid_match_ms_saved"], 92.0)
        strict = {c["released"]: c for c in pareto_plot.comparisons(self.stats, self.rows, 0.05)}["20:cfg4.8:released"]
        self.assertEqual(strict["fid_match"]["name"], "32:cfg4.8:HH-masked")
        self.assertEqual(loose["within_latency_budget"]["name"], "20:cfg4.8:HH-masked")

    def test_same_wait_tolerance_admits_near_ties(self):
        from mind_the_cache.benchmarks.extended import pareto_plot

        def pick(tol):
            return {c["released"]: c for c in pareto_plot.comparisons(self.stats, self.rows, 0.1, tol)}[
                "20:cfg4.8:released"
            ]

        # Strictly no slower than 242 ms excludes optimized-32 at 248 ms (2.5% slower)...
        self.assertEqual(pick(0)["within_latency_tolerance"]["name"], "20:cfg4.8:HH-masked")
        self.assertEqual(pick(0.02)["within_latency_tolerance"]["name"], "20:cfg4.8:HH-masked")
        # ...a 3% tolerance admits it and picks it for its better FID, keeping the strict pick alongside.
        loose = pick(0.03)
        self.assertEqual(loose["within_latency_tolerance"]["name"], "32:cfg4.8:HH-masked")
        self.assertEqual(loose["within_latency_budget"]["name"], "20:cfg4.8:HH-masked")
        self.assertAlmostEqual(loose["extra_ms_within_tolerance"], 6.0)
        self.assertAlmostEqual(loose["better_fid_within_tolerance"], 0.5)
        self.assertEqual(loose["latency_tolerance_contrast"]["delta_fid_ci"], [-0.6, -0.4])
        # Reversed stored contrasts are negated correctly.
        r32 = {c["released"]: c for c in pareto_plot.comparisons(self.stats, self.rows, 0.1)}["32:cfg4.8:released"]
        self.assertEqual(r32["fid_match"]["name"], "32:cfg4.8:HH-masked")
        self.assertEqual(r32["fid_match_contrast"]["delta_fid_ci"], [-0.05, 0.05])


def fake_run(d, cfg, steps_list, n, chunk, blocks, rng, identical_steps=(), shared=None):
    """A complete synthetic run directory as the driver would write it."""
    d.mkdir(parents=True)
    tag = cfg_tag(cfg)
    common = dict(
        gpu="NVIDIA H20",
        torch="x",
        cuda="x",
        commit="c",
        source={},
        checkpoint="k",
        tokenizer="t",
        seed=41,
        arms=list(ARMS),
        cfg=cfg,
        cfg_tag=tag,
        steps=sorted(steps_list),
        orders={str(s): f"orders{s}" for s in steps_list},
    )
    pareto.write(
        protocol_path(d, "timing", cfg),
        dict(common, phase="timing", blocks=blocks, warmups=1, stats=None, images=n, batch=1, chunk=chunk),
    )
    pareto.write(
        protocol_path(d, "fid", cfg),
        dict(common, phase="fid", blocks=blocks, warmups=1, images=n, batch=1, chunk=chunk, stats=shared["stats_hash"]),
    )
    for s in steps_list:
        for phase in ("timing", "fid"):
            pareto.write(gate_path(d, phase, s, cfg), dict(released=dict(passed=True), optimized=dict(passed=True)))
        rows = [
            dict(block=b, arm=arm, ms=float(100 + s * 5 + 3 * (arm == "released") + rng.random()))
            for b in range(blocks)
            for arm in ARMS
        ]
        pareto.write(
            timing_path(d, s, cfg),
            dict(
                complete=True,
                steps=s,
                cfg=cfg,
                cfg_tag=tag,
                rows=rows,
                medians={arm: float(np.median([r["ms"] for r in rows if r["arm"] == arm])) for arm in ARMS},
            ),
        )
        fids, base_tokens = {}, rng.integers(0, 16384, size=(n, 256)).astype(np.uint16)
        for arm in ARMS:
            x = rng.normal(size=(n, pareto_stats_dim()), scale=1 + 0.1 * (cfg == 5.4)) + 0.05 * s
            tokens = base_tokens.copy()
            if arm == "HH-masked" and s not in identical_steps:
                tokens[::2, 0] += 1
            for lo in range(0, n, chunk):
                fp, tp = chunk_paths(d, s, cfg, arm, lo)
                np.save(fp, x[lo : lo + chunk].astype(np.float32))
                np.save(tp, tokens[lo : lo + chunk])
            fids[arm] = shared["fid"](torch.as_tensor(x.astype(np.float32), dtype=torch.float64))
        pareto.write(
            fid_path(d, s, cfg), dict(complete=True, steps=s, cfg=cfg, cfg_tag=tag, images=n, batch=1, fid=fids)
        )


def pareto_stats_dim():
    from mind_the_cache.benchmarks.extended import pareto_stats

    return pareto_stats.FEATURE_DIM


@unittest.skipIf(torch is None, "needs torch and numpy")
class StatsTests(unittest.TestCase):
    def test_multi_cfg_bootstrap_resumes_and_plots(self):
        from mind_the_cache.benchmarks.extended import pareto_plot, pareto_stats

        dim = 8
        with TemporaryDirectory() as tmp, mock.patch.object(pareto_stats, "FEATURE_DIM", dim):
            tmp = Path(tmp)
            rng = np.random.default_rng(0)
            ref = tmp / "ref.npz"
            np.savez(ref, mu=np.zeros(dim), sigma=np.eye(dim))
            shared = dict(stats_hash=pareto.digest(ref), fid=pareto.fid_factory(np.zeros(dim), np.eye(dim), "cpu"))
            primary, secondary = tmp / "cfg4.8/pilot", tmp / "cfg5.4/pilot"
            fake_run(primary, 4.8, [20, 32], 40, 20, 4, rng, identical_steps=(20,), shared=shared)
            fake_run(secondary, 5.4, [32], 40, 20, 4, rng, shared=shared)
            out = tmp / "analysis"
            args = [
                "--runs",
                str(primary),
                str(secondary),
                "--out",
                str(out),
                "--stats",
                str(ref),
                "--resamples",
                "5",
                "--device",
                "cpu",
                "--allow-pilot",
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                pareto_stats.main(args)
            stats = json.loads((out / "pareto_stats.json").read_text())
            names = [p["name"] for p in stats["points"]]
            self.assertEqual(
                names,
                [
                    "20:cfg4.8:released",
                    "20:cfg4.8:HH-masked",
                    "32:cfg4.8:released",
                    "32:cfg4.8:HH-masked",
                    "32:cfg5.4:released",
                    "32:cfg5.4:HH-masked",
                ],
            )
            self.assertEqual(stats["cfgs"], [4.8, 5.4])
            self.assertEqual(stats["analysis"]["dtype"], "float64")
            self.assertEqual(
                {(r["cfg_tag"], tuple(r["steps"])) for r in stats["runs"]}, {("cfg4.8", (20, 32)), ("cfg5.4", (32,))}
            )
            agree = {(a["steps"], a["cfg"]): a["identical_images"] for a in stats["arm_agreement"]}
            self.assertEqual(agree, {(20, 4.8): 1.0, (32, 4.8): 0.5, (32, 5.4): 0.5})
            self.assertTrue(
                any(
                    c["reference"] == "32:cfg4.8:released" and c["alternative"] == "32:cfg5.4:released"
                    for c in stats["contrasts"]
                )
            )
            self.assertEqual(len(list((out / "bootstrap").glob("*.npz"))), 6)
            draws = np.load(out / "pareto_bootstrap_draws.npz")["fid"]
            # Resume: checkpointed draws are reused and give identical results.
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                pareto_stats.main(args)
            self.assertEqual(log.getvalue().count("reusing"), 6)
            np.testing.assert_array_equal(draws, np.load(out / "pareto_bootstrap_draws.npz")["fid"])
            with self.assertRaises(ValueError):  # changed inputs never reuse old draws
                pareto_stats.main(args[:-3] + ["--seed", "9", "--device", "cpu", "--allow-pilot"])
            with self.assertRaises(ValueError):  # the same steps and CFG twice
                pareto_stats.main(
                    [
                        "--runs",
                        str(primary),
                        str(primary),
                        "--out",
                        str(tmp / "dup"),
                        "--stats",
                        str(ref),
                        "--device",
                        "cpu",
                        "--allow-pilot",
                        "--resamples",
                        "2",
                    ]
                )
            with self.assertRaises(ValueError):  # pilot runs need explicit permission
                pareto_stats.main(args[:-1])
            with contextlib.redirect_stdout(io.StringIO()):
                pareto_plot.main(["--analysis", str(out), "--allow-pilot"])
            for name in ("pareto.pdf", "pareto.png", "pareto.csv", "pareto_comparisons.json"):
                self.assertTrue((out / name).exists(), name)
            report = json.loads((out / "pareto_comparisons.json").read_text())
            self.assertEqual(
                {c["released"] for c in report["comparisons"]},
                {"20:cfg4.8:released", "32:cfg4.8:released", "32:cfg5.4:released"},
            )
            self.assertEqual(
                [(h["released"], h["optimized"]) for h in report["headline"]],
                [("20:cfg4.8:released", "32:cfg4.8:HH-masked"), ("20:cfg4.8:released", "32:cfg5.4:HH-masked")],
            )
            self.assertEqual((report["fid_margin"], report["latency_tolerance"]), (0.1, 0.03))
            # Results changed after the bootstrap: plotting refuses stale statistics.
            path = timing_path(primary, 20, 4.8)
            path.write_text(path.read_text() + " ")
            with self.assertRaises(ValueError):
                pareto_plot.main(["--analysis", str(out), "--allow-pilot"])


if __name__ == "__main__":
    unittest.main()
