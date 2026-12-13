"""Launch complete measurement protocols with verified assets and fresh output directories."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys

from mind_the_cache.assets import REQUIRED, resolve
from mind_the_cache.benchmarks.extended import replay_check
from mind_the_cache.benchmarks.extended.graph_summary import MODES

MODULE = "mind_the_cache.benchmarks.extended"
SEED = 41


def execution_plan(pilot=False, profile=False):
    """Rotate a common shuffle so each mode runs once in each position."""
    modes = list(MODES)
    random.Random(SEED).shuffle(modes)
    campaigns = 1 if pilot else len(modes)
    return dict(
        campaigns=campaigns,
        blocks=2 if pilot else 30,
        warmups=2 if pilot else 5,
        profile_blocks=1 if pilot else 3,
        seed=SEED,
        batch=1,
        steps=20,
        cfg=4.8,
        pilot=pilot,
        no_profile=not profile,
        campaign_orders=[modes[i:] + modes[:i] for i in range(campaigns)],
    )


def invoke(command, log=None, **env):
    command = list(map(str, command))
    if log is None:
        subprocess.run(command, check=True, env={**os.environ, **env})
        return
    print(f"  {log.stem}  →  {log}", flush=True)
    with log.open("a", encoding="utf-8") as f:
        try:
            subprocess.run(command, check=True, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Process exited with status {error.returncode}. See {log}") from error


def module(name):
    return [sys.executable, "-m", f"{MODULE}.{name}"]


def check_replay(out, files, gpu, count):
    """Generate the same requests in two fresh processes with independent model loads."""
    plan = execution_plan(pilot=True)
    common = module("graph_request") + ["--require-gpu", gpu, "--check-pairs", count]
    for key in ("checkpoint", "tokenizer", "orders"):
        common += [f"--{key}", files[key]]
    for key in ("batch", "steps", "cfg", "warmups", "blocks", "seed"):
        common += [f"--{key}", plan[key]]
    for mode in replay_check.MODES:
        invoke(common + ["--mode", mode, "--out", out / f"{mode}.json"], out / f"{mode}.log")
    replay_check.summarize(out, count)


def graphs(out, files, gpu, pilot, profile):
    plan = execution_plan(pilot, profile)
    plan["gpu"] = gpu
    (out / "launch_protocol.json").write_text(json.dumps(plan, indent=2) + "\n")
    for name in ("logs", "profiles", "timing"):
        (out / name).mkdir()
    common = module("graph_request")
    for k in ("checkpoint", "tokenizer", "orders"):
        common += [f"--{k}", files[k]]
    common += [
        "--require-gpu",
        gpu,
        "--warmups",
        plan["warmups"],
        "--steps",
        plan["steps"],
        "--batch",
        plan["batch"],
        "--cfg",
        plan["cfg"],
    ]

    def process(name, command):
        # A compile in an earlier process must not warm the cache of the next one.
        invoke(
            command,
            out / "logs" / f"{name}.log",
            TORCHINDUCTOR_CACHE_DIR=str(out / "inductor" / name),
            TRITON_CACHE_DIR=str(out / "triton" / name),
        )

    for i, order in enumerate(plan["campaign_orders"]):
        for mode in order:
            name = f"{i}_{mode}"
            process(
                name,
                common
                + [
                    "--mode",
                    mode,
                    "--campaign",
                    i,
                    "--seed",
                    SEED + 1000 * i,
                    "--blocks",
                    plan["blocks"],
                    "--out",
                    out / "timing" / f"{name}.json",
                ],
            )
    if profile:
        for mode in MODES:
            base = out / "profiles" / mode
            args = [
                "nsys",
                "profile",
                "--trace=cuda,nvtx",
                "--cuda-graph-trace=node",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--force-overwrite=false",
                f"--output={base}",
            ]
            process(
                f"profile_{mode}",
                args
                + common
                + [
                    "--mode",
                    mode,
                    "--seed",
                    SEED,
                    "--profile",
                    "--blocks",
                    plan["profile_blocks"],
                    "--out",
                    f"{base}_timing.json",
                ],
            )
            invoke(
                ["nsys", "export", "--type=sqlite", f"--output={base}.sqlite", f"{base}.nsys-rep"],
                out / "logs" / f"profile_{mode}.log",
            )
    args = module("graph_summary") + [
        "--out",
        out,
        "--campaigns",
        plan["campaigns"],
        "--profile-blocks",
        plan["profile_blocks"],
    ]
    invoke(args if profile else args + ["--no-profile"])


def regroup(out, files, gpu):
    cmd = module("schedules") + [
        "--out",
        out,
        "--gpu",
        gpu,
        "--only",
        "reuse",
        "--checkpoint-256",
        files["checkpoint"],
        "--tokenizer",
        files["tokenizer"],
        "--orders-256",
        files["orders"],
    ]
    invoke(cmd + (["--stats-256", files["fid_stats"]] if "fid_stats" in files else ["--timing-only"]))


def steps(out, files, gpu):
    """Use the published orders at 20 and 32 steps and generate the missing two schedules."""
    orders = out / "orders"
    orders.mkdir()
    for n, key in ((20, "orders"), (32, "orders_32")):
        shutil.copyfile(files[key], orders / f"res256_steps{n}_repulsion2.json")
    count = 50000 if "fid_stats" in files else 30
    invoke(
        module("pareto_orders")
        + [
            "generate",
            "--orders-dir",
            orders,
            "--steps",
            16,
            24,
            "--workers",
            min(8, os.cpu_count() or 1),
            "--count",
            count,
        ]
    )
    invoke(
        module("pareto_orders")
        + [
            "validate",
            "--orders-dir",
            orders,
            "--report",
            out / "orders.json",
            "--need",
            *(f"{n}={count}" for n in (16, 20, 24, 32)),
        ]
    )
    args = [
        "--checkpoint",
        files["checkpoint"],
        "--tokenizer",
        files["tokenizer"],
        "--orders-dir",
        orders,
        "--require-gpu",
        gpu,
    ]
    for cfg, counts in ((4.8, (16, 20, 24, 32)), (5.4, (32,))):
        run = out / f"cfg{cfg}"
        opts = args + ["--out", run, "--cfg", cfg, "--steps", *counts]
        invoke(module("pareto") + ["timing", *opts])
        if "fid_stats" in files and cfg == 4.8:
            invoke(module("pareto") + ["fid", *opts, "--stats", files["fid_stats"]])
    if "fid_stats" in files:
        invoke(
            module("pareto_stats")
            + ["--runs", out / "cfg4.8", "--stats", files["fid_stats"], "--out", out / "analysis"]
        )


def readers(out, files):
    cli = [sys.executable, "-m", "mind_the_cache"]
    common = ["--ckpt", files["checkpoint"], "--vq", files["tokenizer"]]
    for n in (1, 16, 24, 32, 40, 48, 64):
        invoke(cli + ["readers", "replay", *common, "--replay-batch", n, "--out", out / f"replay_b{n}.json"])
    invoke(cli + ["readers", "full", *common, "--out", out / "full.json", "--replay-dir", out])
    invoke(cli + ["readers-summary", out])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["graphs", "regroup", "steps", "readers", "check-replay"])
    parser.add_argument("--pairs", type=int, help="Number of image pairs for check-replay")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", help="Require this substring in the device name")
    parser.add_argument("--profile", action="store_true", help="Also capture Nsight Systems traces for graphs")
    parser.add_argument("--pilot", action="store_true", help="Short graph run with one campaign")
    parser.add_argument("--fid", action="store_true", help="Run paired quality evaluations for steps or regroup")
    parser.add_argument("--assets", type=Path, help="Manifest from mind-the-cache prepare")
    a = parser.parse_args(argv)
    if a.study == "check-replay":
        if a.pairs is None or not 1 <= a.pairs <= replay_check.MAX_PAIRS:
            parser.error("check-replay requires --pairs between 1 and 50000")
    elif a.pairs is not None:
        parser.error("--pairs applies only to check-replay")
    if a.study != "graphs" and (a.profile or a.pilot):
        parser.error("--profile and --pilot apply only to graphs")
    if a.study not in ("regroup", "steps") and a.fid:
        parser.error("--fid requires regroup or steps")
    if a.profile and shutil.which("nsys") is None:
        parser.error("Install Nsight Systems to capture traces, or omit --profile")
    if a.out.exists():
        parser.error("Output exists. Choose a new directory.")
    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported() or torch.version.hip is not None:
        parser.error("Expose one NVIDIA GPU with BF16 support, for example with CUDA_VISIBLE_DEVICES=0")
    gpu = torch.cuda.get_device_name()
    if a.gpu and a.gpu.lower() not in gpu.lower():
        parser.error(f"Expected {a.gpu}, found {gpu}")
    names = (*REQUIRED, "fid_stats") if a.fid else REQUIRED
    files = resolve(a.assets, names=names, check=True)
    out = a.out.resolve()
    out.mkdir(parents=True)
    if a.study == "check-replay":
        check_replay(out, files, gpu, a.pairs)
    elif a.study == "graphs":
        graphs(out, files, gpu, a.pilot, a.profile)
    elif a.study == "regroup":
        regroup(out, files, gpu)
    elif a.study == "steps":
        steps(out, files, gpu)
    else:
        readers(out, files)


if __name__ == "__main__":
    main()
