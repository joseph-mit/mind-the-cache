"""The ``mind-the-cache`` command.

Each subcommand lives in its own module, imported only when that subcommand runs, so
``mind-the-cache --help`` and the offline results commands never load PyTorch.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys

from mind_the_cache import __version__

# (command, module, one-line description). Grouped as shown by --help.
GROUPS = [
    ("Results without a GPU", [
        ("results", None, "recompute the published comparisons from the packaged measurements"),
        ("verify-results", None, "check the packaged measurements and frozen programs for integrity"),
        ("accounting", "mind_the_cache.cache.accounting", "schedule arithmetic and logical K/V payload per step"),
        ("plots", "mind_the_cache.results.plots", "draw the README charts from the packaged measurements"),
        ("demo", "mind_the_cache.demo.server", "local viewer for the decoding schedule and recorded traces"),
    ]),
    ("Assets", [
        ("prepare", None, "download and verify the checkpoint, tokenizer and orders"),
    ]),
    ("Generation and timing (CUDA)", [
        ("generate", "mind_the_cache.generate", "generate images from a fixed seed with one implementation"),
        ("request", "mind_the_cache.benchmarks.request", "parity-gated, matched timing of complete image requests"),
        ("cache-study", "mind_the_cache.benchmarks.cache_study", "the full cache study: source, target and pairs"),
        ("probe", "mind_the_cache.benchmarks.probe", "layout writes and repeated reads on fixed step shapes"),
        ("readers", "mind_the_cache.benchmarks.readers", "reader sweep, replay gate and single-layer timing"),
        ("attention", "mind_the_cache.benchmarks.attention", "profile attention implementations in full generation"),
        ("model-studies", "mind_the_cache.benchmarks.model_studies", "profiles, kernels, replay and FID uncertainty"),
        ("paired-replay", "mind_the_cache.benchmarks.paired_replay",
         "split attention on saved activations; paired runs on one clock"),
        ("profile-dram", "mind_the_cache.benchmarks.profile_dram", "one attention step for Nsight Compute counters"),
        ("demo-record", "mind_the_cache.demo.record", "record a demo trace for each cache implementation"),
    ]),
    ("Fusion experiments (CUDA)", [
        ("fusion-proposals", "mind_the_cache.benchmarks.fusion.proposals",
         "unprofiled timing, replay, tuning and FID for fused readers"),
        ("partial-fusion", "mind_the_cache.benchmarks.fusion.partial", "two-kernel partial fusion"),
        ("fusion-stages", "mind_the_cache.benchmarks.fusion.stages", "projection, mask and split stage ablations"),
        ("attention-core", "mind_the_cache.benchmarks.fusion.attention_core",
         "attention core on captured Q/K/V against FP64"),
        ("output-projection", "mind_the_cache.benchmarks.fusion.output_projection",
         "shared output projection on saved core outputs"),
    ]),
    ("Quality (CUDA)", [
        ("fid-pair", "mind_the_cache.quality.fid_pair", "matched FID-50K for released and range writes"),
        ("fid-sample", "mind_the_cache.quality.fid_sample", "exploratory FID-5K for several readers"),
        ("inception-features", "mind_the_cache.quality.features", "save per-image Inception features"),
    ]),
    ("CPU studies and summaries", [
        ("replay", "mind_the_cache.benchmarks.replay", "teacher-forced replay of a small LPD on the CPU"),
        ("cpu-experiment", "mind_the_cache.benchmarks.cpu.experiment", "fixed-token CPU timing, source and target"),
        ("cpu-study", "mind_the_cache.benchmarks.cpu.study", "measure candidates and freeze selection rules"),
        ("cpu-diagnostics", "mind_the_cache.benchmarks.cpu.diagnostics", "correctness and adapter diagnostics"),
        ("cpu-audit", "mind_the_cache.benchmarks.cpu.audit", "dense teacher-forced attention reference"),
        ("cpu-analysis", "mind_the_cache.benchmarks.cpu.analysis", "tables from CPU study records"),
        ("cpu-summary", "mind_the_cache.benchmarks.cpu.summary", "replay times and selection cost"),
        ("cpu-export", "mind_the_cache.benchmarks.cpu.export", "export CPU observations as tables"),
        ("cpu-plots", "mind_the_cache.benchmarks.cpu.plots", "figures from CPU study records"),
        ("rank", "mind_the_cache.search.rank", "rank layout/reader pairs from probes"),
        ("score", "mind_the_cache.search.score", "replay search orders against measured trials"),
        ("transfer", "mind_the_cache.search.transfer", "freeze source rankings and score held-out data"),
        ("proposals", "mind_the_cache.search.proposals", "budgeted evaluation of cache proposals on the CPU"),
        ("readers-summary", "mind_the_cache.benchmarks.readers_summary", "summarize reader-sweep records"),
        ("attention-summary", "mind_the_cache.benchmarks.attention_summary",
         "median speedups from repeated attention runs"),
        ("fusion-summary", "mind_the_cache.benchmarks.fusion.proposals_summary", "summarize fused-reader trials"),
        ("fusion-stages-summary", "mind_the_cache.benchmarks.fusion.stages_summary", "summarize stage ablations"),
    ]),
]
COMMANDS = {name: (module, text) for _, items in GROUPS for name, module, text in items}


def usage() -> str:
    lines = [f"usage: mind-the-cache <command> [options]   (version {__version__})", "",
             "Run 'mind-the-cache <command> --help' for the options of one command.", ""]
    for title, items in GROUPS:
        lines.append(f"{title}:")
        lines += [f"  {name:<22} {text}" for name, _, text in items]
        lines.append("")
    return "\n".join(lines)


def results_command(argv) -> int:
    parser = argparse.ArgumentParser(prog="mind-the-cache results", description=COMMANDS["results"][1])
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    opt = parser.parse_args(argv)
    from mind_the_cache.results.analysis import analyze, report

    result = analyze()
    if opt.json:
        def encode(value):
            return value.as_dict() if hasattr(value, "as_dict") else value
        print(json.dumps({k: [encode(x) for x in v] if isinstance(v, list) else encode(v)
                          for k, v in result.items()}, indent=2))
    else:
        print(report(result))
    return 0


def verify_results_command(argv) -> int:
    argparse.ArgumentParser(prog="mind-the-cache verify-results", description=COMMANDS["verify-results"][1]
                            ).parse_args(argv)
    from mind_the_cache.results.integrity import IntegrityError, check_all

    try:
        counts = check_all()
    except IntegrityError as error:
        print(f"FAILED: {error}", file=sys.stderr)
        return 1
    print("Packaged measurements are complete and unmodified: " + ", ".join(f"{v} {k.replace('_', ' ')}"
                                                                         for k, v in counts.items()))
    return 0


def prepare_command(argv) -> int:
    from mind_the_cache.assets import ASSETS, REQUIRED, default_home, prepare

    parser = argparse.ArgumentParser(prog="mind-the-cache prepare", description=COMMANDS["prepare"][1])
    parser.add_argument("--home", help=f"install folder (default: {default_home()})")
    parser.add_argument("--with-fid-stats", action="store_true", help="also fetch the ImageNet FID statistics")
    parser.add_argument("--local", nargs="+", default=[], metavar="NAME=PATH",
                        help=f"verify and use files you already have; names: {', '.join(ASSETS)}")
    opt = parser.parse_args(argv)
    local = {}
    for item in opt.local:
        name, _, path = item.partition("=")
        if name not in ASSETS or not path:
            parser.error(f"--local expects NAME=PATH with NAME in {', '.join(ASSETS)}")
        local[name] = path
    names = (*REQUIRED, "fid_stats") if opt.with_fid_stats else REQUIRED
    manifest = prepare(opt.home, names, local)
    print(f"Verified {', '.join(names)}. Manifest: {manifest}")
    return 0


BUILTIN = {"results": results_command, "verify-results": verify_results_command, "prepare": prepare_command}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if argv[0] == "--version":
        print(__version__)
        return 0
    command, rest = argv[0], argv[1:]
    if command not in COMMANDS:
        print(f"Unknown command {command!r}.\n\n{usage()}", file=sys.stderr)
        return 2
    if command in BUILTIN:
        return BUILTIN[command](rest)
    module = importlib.import_module(COMMANDS[command][0])
    if hasattr(module, "add_arguments"):
        parser = argparse.ArgumentParser(prog=f"mind-the-cache {command}", description=module.__doc__,
                                         formatter_class=argparse.RawDescriptionHelpFormatter)
        module.add_arguments(parser)
        return module.run(parser.parse_args(rest)) or 0
    sys.argv = [f"mind-the-cache {command}", *rest]  # argparse uses this for its usage line
    return module.main(rest) or 0


if __name__ == "__main__":
    sys.exit(main())
