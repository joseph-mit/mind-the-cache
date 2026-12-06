"""Draw the README charts from the packaged measurements (needs the ``plots`` extra).

Each chart is written twice, for light and dark page backgrounds. Backgrounds are
transparent and text is converted to outlines, so the charts look the same everywhere.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from mind_the_cache.results.data import rows

THEMES = {
    "light": dict(main="#14284b", muted="#a7bde3", accent="#b8281d", ink="#1d1d1f", soft="#6e6e73",
                  grid="#e5e5ea", halo="#ffffff"),
    "dark": dict(main="#dfe7f5", muted="#4d6690", accent="#ff5e4d", ink="#f5f5f7", soft="#a1a1a6",
                 grid="#2c2f36", halo="#0d1117"),
}
FONTS = ("Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans")


def _style(plt, theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(FONTS), "font.size": 11,
        "svg.fonttype": "path", "axes.edgecolor": t["grid"], "axes.labelcolor": t["soft"],
        "xtick.color": t["soft"], "ytick.color": t["soft"], "text.color": t["ink"],
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "savefig.transparent": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return t


def _finish(fig, ax, t, path, grid_axis):
    ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)


def request_times(path: Path, theme: str):
    import matplotlib.pyplot as plt

    t = _style(plt, theme)
    table = rows("cache_requests.csv")
    cells = [("released", "Released LPD"), ("HH-indexed", "Index-list writes"), ("HH-masked", "Range writes")]
    fig, ax = plt.subplots(figsize=(9.6, 3.2))
    medians = {}
    for y, (cell, label) in enumerate(reversed(cells)):
        values = [float(r["request_ms"]) for r in table if r["run"] == "source20" and r["cell"] == cell]
        medians[cell] = median(values)
        color = t["main"] if cell == "HH-masked" else t["muted"]
        ax.scatter(values, [y] * len(values), s=46, color=color, edgecolors=t["halo"], linewidths=1.6, zorder=3)
        ax.plot([medians[cell]] * 2, [y - 0.26, y + 0.26], color=t["ink"], linewidth=1.6, zorder=4)
        ax.text(medians[cell], y + 0.34, f"{medians[cell]:.1f} ms", ha="center", va="bottom", fontsize=10.5)
    saving = 1 - medians["HH-masked"] / medians["HH-indexed"]
    ax.annotate("", xy=(medians["HH-masked"] + 1, 0.6), xytext=(medians["HH-indexed"] - 1, 0.6),
                arrowprops=dict(arrowstyle="-|>", color=t["accent"], linewidth=1.2, mutation_scale=10))
    ax.text(medians["HH-indexed"] + 3, 0.6, f"{100 * saving:.1f}% less from ranges alone", va="center",
            color=t["accent"], fontsize=10.5)
    ax.set_yticks(range(len(cells)), [label for _, label in reversed(cells)], fontsize=11.5, color=t["ink"])
    ax.set_xlabel("Time to a decoded image (ms)   ·   dots: 7 matched blocks   ·   bars: medians", labelpad=10)
    ax.set_xlim(140, 262)
    ax.set_ylim(-0.6, 2.9)
    ax.spines["left"].set_visible(False)
    _finish(fig, ax, t, path, "x")
    plt.close(fig)


def readers_by_batch(path: Path, theme: str):
    import matplotlib.pyplot as plt

    t = _style(plt, theme)
    table = rows("reader_sweep.csv")
    values = defaultdict(list)
    for r in table:
        values[(int(r["batch"]), r["implementation"])].append(float(r["ms_per_image"]))
    batches = sorted({b for b, _ in values})
    series = [("contiguous", "PyTorch reader", t["main"], -0.022),
              ("query_buffer_triton", "Direct kernel", t["muted"], 0.022),
              ("fused_query", "Fused kernel", t["accent"], 0)]
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.axhline(1, color=t["soft"], linewidth=0.8, zorder=2)
    for impl, label, color, offset in series:
        relative = [median(values[(b, impl)]) / median(values[(b, "contiguous")]) for b in batches]
        ax.plot(batches, relative, color=color, linewidth=2, marker="o", markersize=6.5,
                markeredgecolor=t["halo"], markeredgewidth=1.5, zorder=3)
        ax.text(batches[-1] + 2, relative[-1] + offset, label, va="center", fontsize=11)
    ax.set_xticks(batches)
    ax.set_xlim(-1, batches[-1] + 16)
    ax.set_xlabel("Images per batch", labelpad=10)
    ax.set_ylabel("Time per image vs PyTorch reader", labelpad=10)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}×")
    _finish(fig, ax, t, path, "y")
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
    opt.out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        suffix = "" if theme == "light" else "-dark"
        request_times(opt.out / f"request_times{suffix}.svg", theme)
        readers_by_batch(opt.out / f"readers_by_batch{suffix}.svg", theme)
    print(f"Wrote light and dark request_times and readers_by_batch charts to {opt.out}")
