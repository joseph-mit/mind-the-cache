"""Draw the LPD cache figures from the recorded CPU timings and group orders."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

try:  # the plots extra; --help works without it
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator, PercentFormatter
except ImportError:
    matplotlib = None

from mind_the_cache.benchmarks.probe import fit_line
from mind_the_cache.cache.schedule import Step, steps

HOSTS = (("apple-m1", "Apple M1"), ("xeon", "Intel Xeon"))
BLUE, INK, GRAY = "#355CC9", "#1B2838", "#526174"
LIGHT, GRID = "#E2EAFB", "#DCE2EA"
READS = (0, 1, 2, 4, 8)
COMPARISONS = (
    ("transfer_replays.csv", "target", "released", "HH-masked", "Reusable cache vs. release\n2 layers, 32 steps"),
    ("replays.csv", "development20", "HH-masked", "last", "Query-only final layer\n2 layers, 20 steps"),
    ("replays.csv", "development32", "HH-masked", "last", "Query-only final layer\n2 layers, 32 steps"),
    ("replays.csv", "depth24", "ordinary", "last", "Query-only final layer\n24 layers, 20 steps"),
)


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, output, name, title):
    fig.savefig(output / name, dpi=170, facecolor="white",
                metadata={"Software": "Matplotlib", "Title": title})
    plt.close(fig)


def panel_title(ax, label, title):
    ax.set_title(f"{label}   {title}", loc="left", fontweight="bold",
                 color=INK, fontsize=12, pad=10)


def attention_figure(output):
    step = Step(past=3, added=2, queries=2)
    shape = (step.added + step.queries, step.end)
    cells = np.zeros(shape)
    cells[:step.added, step.live:] = 2
    cells[step.added:, step.live:] = 1
    fig, (ax, timeline) = plt.subplots(1, 2, figsize=(8.1, 3.0))
    fig.subplots_adjust(left=.12, right=.98, bottom=.19, top=.76, wspace=.32)
    for panel, title in ((ax, "a   Keys visible to each row"), (timeline, "b   One position at two steps")):
        fig.text(panel.get_position().x0, .93, title, weight="bold", fontsize=11.6, color=INK)
    ax.imshow(cells, cmap=ListedColormap([LIGHT, "#7D8DA8", "white"]),
              interpolation="nearest", aspect="auto", vmin=0, vmax=2)
    ax.set_xticks([1, 3.5, 5.5], ["Earlier (3)", "New (2)", "Query (2)"])
    ax.xaxis.tick_top()
    ax.set_yticks([.5, 2.5], ["Context", "Queries"])
    ax.vlines(np.arange(.5, step.end-1), -.5, shape[0]-.5, colors="white", linewidth=1.4)
    ax.hlines(np.arange(.5, shape[0]-1), -.5, step.end-.5, colors="white", linewidth=1.4)
    ax.tick_params(axis="both", which="both", length=0)
    for r in range(step.added):
        for c in range(step.live, step.end):
            ax.add_patch(Rectangle((c-.47, r-.47), .94, .94, fill=False,
                                   edgecolor=GRID, linewidth=.8))
            ax.text(c, r, "×", ha="center", va="center", color=GRAY)
    ax.legend(handles=[Patch(facecolor=LIGHT, edgecolor=GRID, label="Stored K/V"),
                       Patch(facecolor="#7D8DA8", label="This step only")],
              loc="upper center", bbox_to_anchor=(.49, -.04), frameon=False,
              ncol=2, handlelength=.9, fontsize=9)
    ax.spines[:].set_visible(False)

    timeline.set(xlim=(0, 1), ylim=(0, 1))
    timeline.axis("off")
    timeline.annotate("", xy=(.045, .20), xytext=(.045, .86),
                      arrowprops={"arrowstyle": "->", "color": GRAY})
    for y, marker in ((.86, "o"), (.20, "s")):
        timeline.plot(.045, y, marker, color=BLUE, markersize=6)
    for y, title, description in (
        (.86, "Query the position", "Its K/V serve the current group."),
        (.20, "Embed the sampled token", "Store its new K/V for later steps."),
    ):
        timeline.text(.12, y, title, va="center", weight="bold", fontsize=11)
        timeline.text(.12, y-.13, description, va="center", fontsize=9.5)
    timeline.text(.12, .53, "Sample an image token", color=GRAY, va="center")
    save(fig, output, "attention-step.png", "Which positions can read each key?")


def schedule_figure(data, output):
    record = json.loads((data / "apple-m1/study.json").read_text())["schedules"]
    groups = np.array([record[key]["groups"] for key in ("small_first", "large_first")])
    prefixes = np.array([[s.past for s in steps(g.tolist())] for g in groups])
    visits = [record[key]["summary"]["later_context_visits"] for key in ("small_first", "large_first")]
    if not np.array_equal(prefixes.sum(axis=1), visits):
        raise ValueError("Summed prefix lengths disagree with the schedule records")
    n = groups.shape[1]
    fig, (grid, ax) = plt.subplots(2, 1, figsize=(8.1, 4.6),
                                   gridspec_kw={"height_ratios": [1, 2.35]})
    fig.subplots_adjust(left=.15, right=.97, top=.90, bottom=.12, hspace=.66)
    panel_title(grid, "a", "Positions predicted at each step")
    grid.imshow(groups, aspect="auto", cmap="Blues", vmin=0, vmax=groups.max()+2,
                extent=(.5, n+.5, 1.5, -.5), interpolation="nearest")
    grid.set_yticks([0, 1], ["Smaller first", "Larger first"])
    grid.set_xticks([])
    grid.spines[:].set_visible(False)
    for i, row in enumerate(groups):
        for step_no, size in enumerate(row, 1):
            grid.text(step_no, i, str(size), ha="center", va="center", fontsize=8.6,
                      color="white" if size > .57*(groups.max()+2) else INK)
    panel_title(ax, "b", "Earlier positions available to attention")
    edges = np.arange(n+1) + .5
    low, high = prefixes
    ax.fill_between(edges, np.r_[low, low[-1]], np.r_[high, high[-1]],
                    step="post", color=LIGHT)
    ax.stairs(high, edges, baseline=None, color=BLUE, linewidth=2, label="Larger first")
    ax.stairs(low, edges, baseline=None, color=GRAY, linewidth=1.8,
              linestyle="--", label="Smaller first")
    ax.set(xlabel="Decoding step", xlim=(.5, n+.5), ylim=(0, 1.12*high.max()),
           xticks=[1, 5, 10, 15, n])
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    widest = int(np.argmax(high-low))
    ax.annotate(f"{int(sum(high-low)):,} extra row visits",
                xy=(widest+1, (high[widest]+low[widest])/2),
                xytext=(n*.60, high.max()*.92), ha="center", fontsize=10,
                fontweight="bold", arrowprops={"arrowstyle": "-", "color": GRAY,
                                                "linewidth": .9})
    save(fig, output, "cache-prefix.png", "Changing cache reuse at fixed attention work")


def paired_savings(records, experiment, reference, candidate):
    by_block = {}
    for row in records:
        name = row["candidate"]
        if row["experiment"] == experiment and name in (reference, candidate):
            measurements = by_block.setdefault(int(row["block"]), {})
            if name in measurements:
                raise ValueError(f"Duplicate {name} in block {row['block']} of {experiment}")
            measurements[name] = median(float(row[f"sample_{i}_ms"]) for i in (1, 2, 3))
    if set(by_block) != set(range(9)) or any(len(pair) != 2 for pair in by_block.values()):
        raise ValueError(f"Incomplete timing pairs in {experiment} for {reference} and {candidate}")
    values = [100*(1-pair[candidate]/pair[reference]) for _, pair in sorted(by_block.items())]
    bootstrap = np.random.default_rng(41).choice(values, (10_000, len(values)))
    lo, hi = np.quantile(np.median(bootstrap, axis=1), [.025, .975])
    return median(values), lo, hi


def latency_figure(data, output):
    fig, (ax, table) = plt.subplots(1, 2, figsize=(8.1, 3.9),
                                    gridspec_kw={"width_ratios": [3.6, 1]})
    fig.subplots_adjust(left=.29, right=.97, top=.88, bottom=.17, wspace=.06)
    ax.set_title("Median time saved and 95% interval", loc="left", fontweight="bold")
    ax.axvline(0, color=GRAY, linewidth=1)
    y = np.arange(len(COMPARISONS))[::-1]
    for i, (directory, _) in enumerate(HOSTS):
        files = {f: rows(data/directory/f) for f in ("replays.csv", "transfer_replays.csv")}
        color, marker, offset = (BLUE, "o", .11) if i == 0 else (GRAY, "s", -.11)
        table.plot(i-.39, len(y)-.38, marker=marker, markersize=4.7, color=color,
                   markerfacecolor=color if i == 0 else "white", clip_on=False)
        table.text(i+.06, len(y)-.38, "M1" if i == 0 else "Xeon", ha="center",
                   va="center", weight="bold", color=color, fontsize=10)
        for baseline, (filename, experiment, ref, new, _) in zip(y, COMPARISONS, strict=True):
            value, lo, hi = paired_savings(files[filename], experiment, ref, new)
            ax.errorbar(value, baseline+offset, xerr=[[value-lo], [hi-value]],
                        fmt=marker, color=color, mfc=color if i == 0 else "white",
                        capsize=3, linewidth=1.65, markersize=5.4)
            table.text(i, baseline, f"{value:.1f}%", ha="center", va="center", color=color)
    ax.set_yticks(y, [entry[-1] for entry in COMPARISONS], fontsize=9)
    ax.set_ylim(-.45, len(y)-.45)
    ax.margins(x=.07)
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Replay time saved relative to the reference")
    ax.grid(axis="x")
    table.set(xlim=(-.56, 1.56), ylim=ax.get_ylim())
    table.axis("off")
    save(fig, output, "final-block-latency.png", "Paired CPU savings and 95% bootstrap intervals")


def read_figure(data, output):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 4.0), sharey="row",
                             gridspec_kw={"height_ratios": [3, 1]})
    fig.subplots_adjust(left=.09, right=.98, top=.87, bottom=.055, wspace=.23, hspace=.65)
    for column, (directory, host) in enumerate(HOSTS):
        ax, table_ax = axes[:, column]
        panel_title(ax, chr(97+column), host)
        observations = [r for r in rows(data/directory/"probes.csv")
                        if r["calibration"]=="original" and r["slot"]=="20-full"]
        write_us, read_ms = [], []
        for cell, label, color, marker, style in (
            ("HH-masked", "Head-major", GRAY, "s", "--"),
            ("NN-masked", "Token-major", BLUE, "o", "-"),
        ):
            medians = []
            for n in READS:
                timings = [float(r["us"]) for r in observations
                           if r["cell"]==cell and int(r["reads"])==n]
                if len(timings) != 5:
                    raise ValueError(f"Expected five measurements for {host}, {cell}, {n} reads")
                medians.append(median(timings))
            write_us.append(f"{medians[0]:.1f}")
            read_ms.append(f"{fit_line(READS, medians)['read_us']/1000:.2f}")
            ax.plot(READS, np.asarray(medians)/1000, linestyle=style, marker=marker,
                    markersize=4.4, color=color, mfc="white" if label=="Head-major" else color,
                    label=label, linewidth=1.65)
        ax.set(xlabel="Reads after one write", xticks=READS, ylim=(-.20, None))
        ax.grid(axis="y")
        ax.legend(loc="upper left", fontsize=8.8, frameon=False)
        if column == 0:
            ax.set_ylabel("Time (ms)")
        table_ax.axis("off")
        table = table_ax.table(cellText=[["Write only (µs)", *write_us], ["Per read (ms)", *read_ms]],
                               colLabels=["", "Head-major", "Token-major"], cellLoc="right",
                               colWidths=[.43,.28,.29], bbox=(0, 0, 1, 1))
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (r,c), cell in table.get_celld().items():
            cell.visible_edges = "B" if r == 0 else ""
            cell.set_edgecolor(GRID)
            if r == 0:
                cell.get_text().set_weight("bold")
            if c == 0:
                cell.get_text().set_ha("left")
    save(fig, output, "repeated-reads.png", "One write followed by repeated attention reads")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder of CPU study records")
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    if matplotlib is None:
        raise SystemExit("Install the plots extra: pip install 'mind-the-cache[plots]'")
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": GRAY,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": .7,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    })
    attention_figure(args.out)
    schedule_figure(args.data, args.out)
    latency_figure(args.data, args.out)
    read_figure(args.data, args.out)
