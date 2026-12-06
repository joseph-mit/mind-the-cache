"""Draw the README charts from the packaged measurements (needs the ``plots`` extra)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from mind_the_cache.results.data import rows

MAIN = "#14284b"      # the series a chart is about
MUTED = "#9db7df"     # comparisons
ACCENT = "#b8432f"    # one highlight per chart
INK = "#14284b"
SOFT_INK = "#6b7686"
GRID = "#e7e2d8"
PAPER = "#fbfaf7"


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT_INK,
                         "xtick.color": SOFT_INK, "ytick.color": SOFT_INK, "svg.fonttype": "none",
                         "font.family": "DejaVu Sans",
                         "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER})


def request_times(path: Path):
    import matplotlib.pyplot as plt

    table = rows("cache_requests.csv")
    cells = [("released", "Released LPD"), ("HH-indexed", "Index-list writes"), ("HH-masked", "Range writes")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    medians = {}
    for y, (cell, label) in enumerate(reversed(cells)):
        values = [float(r["request_ms"]) for r in table if r["run"] == "source20" and r["cell"] == cell]
        medians[cell] = median(values)
        color = MAIN if cell == "HH-masked" else MUTED
        ax.scatter(values, [y] * len(values), s=34, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        ax.plot([medians[cell]] * 2, [y - 0.28, y + 0.28], color=INK, linewidth=2, zorder=4)
        ax.text(medians[cell], y + 0.36, f"{medians[cell]:.1f} ms", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_yticks(range(len(cells)), [label for _, label in reversed(cells)])
    ax.set_xlabel("Time to decoded image (ms); dots are 7 matched blocks, bars are medians")
    ax.set_xlim(140, 260)
    ax.set_ylim(-0.6, 2.9)
    saving = 1 - medians["HH-masked"] / medians["HH-indexed"]
    ax.annotate("", xy=(medians["HH-masked"], 0.62), xytext=(medians["HH-indexed"], 0.62),
                arrowprops=dict(arrowstyle="->", color=ACCENT, linewidth=1.4))
    ax.text(medians["HH-indexed"] + 3, 0.62, f"{100 * saving:.1f}% less from ranges alone", va="center",
            color=ACCENT, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def readers_by_batch(path: Path):
    import matplotlib.pyplot as plt

    table = rows("reader_sweep.csv")
    values = defaultdict(list)
    for r in table:
        values[(int(r["batch"]), r["implementation"])].append(float(r["ms_per_image"]))
    batches = sorted({b for b, _ in values})
    series = [("contiguous", "PyTorch reader", MAIN), ("query_buffer_triton", "Direct kernel", MUTED),
              ("fused_query", "Fused kernel", ACCENT)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for impl, label, color in series:
        relative = [median(values[(b, impl)]) / median(values[(b, "contiguous")]) for b in batches]
        ax.plot(batches, relative, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        offset = {"contiguous": -0.022, "query_buffer_triton": 0.022}.get(impl, 0)
        ax.text(batches[-1] + 1.5, relative[-1] + offset, label, va="center", color=INK, fontsize=9)
    ax.axhline(1, color=SOFT_INK, linewidth=0.8, zorder=2)
    ax.set_xticks(batches)
    ax.set_xlim(0, batches[-1] + 14)
    ax.set_xlabel("Images per batch")
    ax.set_ylabel("Time per image vs PyTorch reader")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    opt = parser.parse_args(argv)
    try:
        import matplotlib
    except ImportError as error:
        raise SystemExit("Install the plots extra: pip install 'mind-the-cache[plots]'") from error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    opt.out.mkdir(parents=True, exist_ok=True)
    request_times(opt.out / "request_times.svg")
    readers_by_batch(opt.out / "readers_by_batch.svg")
    print(f"Wrote request_times.svg and readers_by_batch.svg to {opt.out}")
