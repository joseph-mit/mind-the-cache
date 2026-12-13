"""Vector diagrams and measurements for the paper and repository front page."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np

from PIL import Image
from mind_the_cache.cache.schedule import steps
from mind_the_cache.results.data import rows
from mind_the_cache.results.studies import (
    DATA,
    activity,
    analyze,
    context,
    counts,
    document,
    table,
)

INK, BLUE, MID, LIGHT = "#132E4C", "#215B92", "#648CB6", "#CBDEF2"
RED, ROSE, GRAY = "#AB3449", "#F8DDE3", "#465D74"
FOG, GRID, WHITE = "#EFF4FA", "#C7D5E5", "#FFFFFF"
WIDTH = 396


class Plate:
    """Lay out vector elements in points at the final print width."""

    def __init__(self, height, width=WIDTH):
        self.fig = plt.figure(figsize=(width / 72, height / 72), facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(
        self,
        x,
        y,
        s,
        size=9,
        color=INK,
        bold=False,
        ha="left",
        *,
        fallback_size=None,
        **options,
    ):
        # Keep labels within their allotted width when DejaVu Sans is the fallback.
        font = mpl.font_manager.findfont(
            mpl.font_manager.FontProperties(family=["sans-serif"])
        )
        if "DejaVuSans" in font:
            size = fallback_size if fallback_size is not None else 0.90 * size
        self.ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha=ha,
            va="center",
            **options,
        )

    def line(self, x, y, x2, y2, color=GRID, lw=0.7, ls="-"):
        self.ax.plot(
            [x, x2],
            [y, y2],
            linewidth=lw,
            color=color,
            ls=ls,
            solid_capstyle="butt",
            zorder=1.5,
        )

    def arrow(self, x, y, x2, y2, color=GRAY):
        self.ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (x2, y2),
                arrowstyle="-|>",
                linewidth=0.95,
                mutation_scale=8,
                shrinkA=0,
                shrinkB=0,
                color=color,
            )
        )

    def box(self, x, y, w, h, color=FOG, edge="none", lw=0.5):
        self.ax.add_patch(
            Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw)
        )

    def title(self, x, y, n, title):
        self.ax.add_patch(Circle((x + 5.7, y), 5.7, facecolor=INK))
        self.text(x + 5.7, y, n, 8.5, WHITE, True, "center")
        self.text(x + 15, y, title, 10.1, INK, True)

    def dot(self, x, y, r, color=INK, edge=WHITE):
        self.ax.add_patch(
            Circle((x, y), r, facecolor=color, edgecolor=edge, lw=0.5, zorder=2)
        )

    def tile(self, x, y, w, h, label, bg=FOG, fg=INK, bold=False, size=9):
        self.box(x, y, w, h, bg)
        self.text(x + w / 2, y + h / 2, label, size, fg, bold, "center")

    def photo(self, array, x, y, w, h):
        self.ax.imshow(
            array,
            extent=(x, x + w, y + h, y),
            origin="upper",
            interpolation="none",
            aspect="auto",
            zorder=0,
        )

    def save(self, out, name, formats):
        for fmt in formats:
            meta = (
                {"Date": None}
                if fmt == "svg"
                else {"CreationDate": None}
                if fmt == "pdf"
                else {}
            )
            self.fig.savefig(out / f"{name}.{fmt}", dpi=240, metadata=meta)
        plt.close(self.fig)


def overview(data):
    """Follow a position in the released order as its cache row changes roles."""
    p = Plate(315)
    order = document("illustration")
    rank = np.argsort(order["spatial_order"]).reshape(16, 16)
    sizes = order["group_sizes"]
    # Spatial ranks start at zero. Cache slot zero holds the class label.
    first, second = steps(sizes)[14:16]
    if (first.past, first.live, first.end, second.end) != (123, 141, 159, 178):
        raise ValueError("Overview requires the 18-position group at step 15")
    target = first.live + 8
    p.title(1, 7, 1, "Write scattered patches to consecutive slots")
    p.text(395, 7, "One image  /  256 positions", 8.9, GRAY, False, "right")
    for x, i in ((1, 14), (325, 15)):
        lo = sum(sizes[: i - 1])
        mid, hi = lo + sizes[i - 1], sum(sizes[: i + 1])
        p.text(x + 35, 22, f"Step {i + 1}", 9.5, INK, True, "center")
        for r, c in np.ndindex(rank.shape):
            t = rank[r, c]
            color = LIGHT if t < lo else BLUE if t < mid else RED if t < hi else FOG
            p.box(x + c * 4.38, 31 + r * 4.38, 4.08, 4.08, color)
        r, c = np.argwhere(rank == target - 1)[0]
        p.box(x + c * 4.38 - 1.45, 31 + r * 4.38 - 1.45, 7, 7, "none", INK, 1.05)
    p.text(198, 22, "18 positions in slots 141–158", 9.6, INK, True, "center")
    for j in range(18):
        x = 111 + 9.7 * j
        for y, c in ((32, RED), (80, BLUE)):
            p.box(x, y, 8.8, 9, c)
    for y in (32, 80):
        p.box(111 + 9.7 * 8 - 1, y - 1, 10.8, 11, "none", INK, 1.2)
    p.text(198, 50, "Markers specify where to draw", 9, RED, True, "center")
    p.arrow(193, 57, 193, 74, INK)
    p.text(186, 65.5, "Sample", 8.7, GRAY, False, "right")
    p.text(200, 65.5, "18 tokens", 8.7, GRAY)
    p.text(198, 98, "Tokens record what was drawn", 9, BLUE, True, "center")
    p.arrow(76, 36, 105, 36, RED)
    p.arrow(290, 84, 319, 84, BLUE)
    p.line(1, 109, 395, 109)
    p.title(1, 121, 2, "Reuse the cache in each of 24 layers")
    p.text(395, 121, "Follow slot 149", 8.8, GRAY, False, "right")
    for j, (x, w, slots) in enumerate(
        (
            (49, 94, "0–122"),
            (145, 84, "123–140"),
            (231, 80, "141–158"),
            (313, 82, "159–177"),
        )
    ):
        p.text(x + w / 2, 135, "Slots " + slots, 8.4, GRAY, j == 2, "center")
        for k in range(2):
            label, bg, fg = (
                ("Stored context", LIGHT, INK)
                if j <= k
                else ("New tokens", BLUE, WHITE)
                if j == k + 1
                else ("Markers", ROSE, RED)
                if j == k + 2
                else ("Unused", FOG, GRAY)
            )
            y = 142 + k * 17
            p.box(x, y, w, 15, bg)
            p.text(x + w / 2, y + 7.6, label, 8.8, fg, j == 2, "center")
    for i in (0, 1):
        p.text(1, 149.5 + 17 * i, f"Step {15 + i}", 8.9, INK, True)
    p.box(230, 141, 82, 34, "none", INK, 0.9)
    p.line(1, 181, 395, 181)
    p.tile(
        1,
        186,
        394,
        14,
        "Two alternative attention kernels, tested separately",
        FOG,
        INK,
        True,
        9.5,
    )
    p.line(200, 205, 200, 254)
    p.title(1, 211, 3, "Fuse projection and attention")
    for x, w, lab, bg, fg in [
        (2, 46, "Project", LIGHT, INK),
        (65, 56, "Copy", ROSE, RED),
        (138, 53, "Attend", LIGHT, INK),
    ]:
        p.box(x, 222, w, 13, bg)
        p.text(x + w / 2, 228.5, lab, 8.7, fg, True, "center")
    p.arrow(50, 228, 63, 228)
    p.arrow(123, 228, 136, 228)
    p.box(2, 239, 189, 14, BLUE)
    p.text(96.5, 246, "Project and attend in one kernel", 8.7, WHITE, True, "center")
    p.title(210, 211, 4, "Skip masked pairs")
    for r in range(4):
        for c in range(7):
            x, y = 210 + 7.1 * c, 222 + 8 * r
            skip = r < 2 and c >= 5
            p.box(
                x,
                y,
                6.5,
                7.2,
                WHITE if skip else RED if c >= 5 else MID if c >= 3 else LIGHT,
                GRID if skip else "none",
            )
            if skip:
                p.line(x + 1, y + 6, x + 6, y + 1, GRAY, 0.7)
    p.text(267, 226, "Tokens see known content.", 8.6, INK, True)
    p.text(267, 238, "Markers can also see other", 8.6)
    p.text(267, 249, "markers in their group.", 8.6)
    p.line(1, 260, 395, 260)
    p.title(1, 271, 5, "Replay 20 steps with standard PyTorch attention")
    p.text(395, 271, "One image on H20", 8.9, GRAY, False, "right")
    times = data["execution"]["modes"]
    reference = times["ordinary_normal"]["ms"]
    for i, (mode, label, color) in enumerate(
        (
            ("ordinary_normal", "Eager", GRAY),
            ("prepared", "Prepared", MID),
            ("step_graph", "Prepared + replay", BLUE),
        )
    ):
        y = 285 + 12 * i
        p.text(1, y, label, 9.0, INK, True)
        latency = times[mode]["ms"]
        w = 200 * latency / reference
        p.box(93, y - 3.7, w, 7.4, color)
        p.text(301, y, f"{latency:.2f} ms", 9.4, INK, i == 2)
        p.text(
            395,
            y,
            "Baseline" if i == 0 else f"{reference / latency:.2f}×",
            8.7 if i == 0 else 10.1 if i == 1 else 12.4,
            GRAY if i == 0 else BLUE,
            i > 0,
            "right",
        )
    return p


def photographs():
    """The four panels in the submitted illustration, in spatial order."""
    with Image.open(BytesIO(DATA.joinpath("poster_tiger.jpeg").read_bytes())) as strip:
        if strip.size != (1584, 427):
            raise ValueError(
                "The four poster panels and their labels must measure 1584 by 427 pixels."
            )
        # Use the native top-to-bottom scan order. The label band starts at row 384.
        return np.asarray(strip.convert("RGB"))[:384]


def addresses(data):
    """Map the highlighted positions to memory and compare paired timing blocks."""
    p = Plate(257)
    schedule = document("illustration")
    order = schedule["spatial_order"]
    ends = np.cumsum(schedule["group_sizes"])
    first, last = ends[13:15]
    frames = photographs()
    side = 394 * frames.shape[0] / frames.shape[1]
    p.photo(frames, 1, 1, 394, side)
    for i, step in enumerate((12, 15, 17, 20)):
        x = 1 + i * (394 - side) / 3
        length = side * ends[step - 1] / len(order)
        p.text(x, 104, f"Step {step}", 9.3, RED if step == 15 else INK, True)
        p.text(
            x + side, 104, f"{ends[step - 1]}/{len(order)}", 8.8, GRAY, False, "right"
        )
        p.box(x, 111, side, 4, GRID)
        p.box(x, 111, length, 4, BLUE)
        if step == 15:
            for pos in order[first:last]:
                r, c = divmod(pos, 16)
                for col, thick in [(WHITE, 2), (RED, 1)]:
                    p.box(
                        x + c * side / 16,
                        1 + r * side / 16,
                        side / 16,
                        side / 16,
                        "none",
                        col,
                        thick,
                    )
            a, b = x + side * first / len(order), x + length
            p.box(a, 111, b - a, 4, RED)
            p.ax.fill([a, b, 218, 99], [115, 115, 124, 124], facecolor=ROSE)
            p.line(a, 115, 99, 124, RED, 0.6)
            p.line(b, 115, 218, 124, RED, 0.6)
    w = 120 / (last - first)
    for j in range(last - first):
        p.box(99 + j * w, 124, w - 0.9, 8.5, ROSE, RED, 0.6)
    p.text(1, 128, f"{last - first} new positions", 9.3, RED, True)
    p.text(228, 128, f"Cache slots {first + 1} through {last}", 9.3, RED, True)
    p.line(1, 141, 395, 141)
    p.text(1, 152, "Four adjacent slots", 10.2, INK, True)
    p.text(1, 173, "List", 9, GRAY, True)
    p.text(1, 198, "Slots", 9, INK, True)
    for j in range(4):
        x = 38 + 23 * j
        p.text(x + 10, 173, str(j + 8), 9.3, GRAY, True, "center")
        p.arrow(x + 10, 180, x + 10, 189)
        p.tile(x, 191, 20, 14, str(j + 8), LIGHT, INK, True)
    for x in (38, 127):
        p.line(x, 213, x, 208, BLUE, 1)
    p.line(38, 213, 127, 213, BLUE, 1)
    p.text(1, 224, "Range", 9, BLUE, True)
    p.text(82, 224, "[8, 12)", 10, BLUE, True, "center")
    p.text(1, 245, "Start at 8, stop before 12.", 8.8, GRAY)
    p.line(138, 147, 138, 254)
    p.text(150, 152, "One image on H20", 10.2, INK, True)
    p.text(394, 152, "Median time", 9, GRAY, True, "right")
    times = {
        (int(r["block"]), r["cell"]): float(r["request_ms"])
        for r in rows("cache_requests.csv")
        if r["run"] == "source20"
    }
    p.line(150, 240, 394, 240)
    for j, (key, label, color) in enumerate(
        [
            ("released", "Released LPD", "#A5B6C9"),
            ("HH-indexed", "Reusable cache, index list", MID),
            ("HH-masked", "Reusable cache, range", BLUE),
        ]
    ):
        sample = [times[k, key] for k in range(1, 8)]
        y = 167 + j * 13
        p.box(150, y - 3.7, 7.4, 7.4, color)
        p.text(163, y, label, 9, INK, j == 2)
        p.text(
            394,
            y,
            f"{np.median(sample):.2f} ms",
            9.5,
            BLUE if j == 2 else INK,
            j == 2,
            "right",
        )
        for i, v in enumerate(sample):
            p.box(154 + 35 * i + 8.7 * j, 240, 7.8, -v * 0.145, color)
            if j == 1:
                p.text(166.5 + 35 * i, 249, str(i + 1), 8.6, GRAY, False, "center")
    return p


def readers(data):
    """Count visible pairs and follow only the temporary rows through each implementation."""
    p = Plate(135)
    p.title(1, 7, "a", "Which keys can a row use?")
    p.title(191, 7, "b", "Where do temporary keys go?")
    p.line(181, 1, 181, 134)
    for x, name, c in [
        (68, "Past", GRAY),
        (101, "New", BLUE),
        (133, "Markers", RED),
        (168, "Keys", GRAY),
    ]:
        p.text(x, 25, name, 8.2, c, True, "center")
    for i in range(4):
        y = 34 + i * 15 + (2 if i >= 2 else 0)
        col = BLUE if i < 2 else RED
        p.text(
            1,
            y + 6.7,
            ("Token " if i < 2 else "Marker ") + str(1 + i % 2),
            8.6,
            col,
            True,
        )
        for j in range(7):
            x = 48 + j * 13.5 + (2 if j >= 3 else 0) + (2 if j >= 5 else 0)
            hidden = i < 2 and j >= 5
            p.box(
                x,
                y,
                12.5,
                13,
                WHITE if hidden else LIGHT if j < 3 else BLUE if j < 5 else ROSE,
                GRID if hidden else "none",
            )
            if hidden:
                p.line(x + 1, y + 12, x + 11.5, y + 1, GRAY, 0.8)
        p.text(168, y + 6.5, "5" if i < 2 else "7", 9.6, col, True, "center")
    for x, w, s, col in [(48, 68.5, "Keep", BLUE), (119.5, 26, "Drop", RED)]:
        p.line(x, 99, x + w, 99, col, 0.95)
        p.text(x + w / 2, 105, s, 8.2, col, True, "center")
    p.tile(1, 115, 174, 18, "2 × 5  +  2 × 7  =  24 visible pairs", FOG, INK, True, 9)
    for i, (name, count) in enumerate((("PyTorch", 4), ("Direct", 2), ("Fused", 0))):
        x = 191 + i * 70
        center = x + 32
        p.text(center, 24, name, 9.35, INK, True, "center")
        if i < 2:
            p.tile(x, 33, 64, 14, "Project", FOG, INK)
            p.arrow(center, 47, center, 54)
            p.tile(x, 54, 64, 14, "Buffer", LIGHT, BLUE, True)
            if i == 0:
                p.arrow(center, 68, center, 75)
                p.tile(x, 75, 64, 14, "Cache", ROSE, RED, True)
                p.arrow(center, 89, center, 96)
            else:
                p.arrow(center, 68, center, 96, BLUE)
            p.tile(x, 96, 64, 14, "Attend", FOG, INK)
        else:
            p.box(x, 33, 64, 77, BLUE)
            p.text(center, 49, "Project", 9, WHITE, True, "center")
            p.arrow(center, 58, center, 70, WHITE)
            p.text(center, 79, "Attend", 9, WHITE, True, "center")
            p.text(center, 99, "One kernel", 8.45, FOG, False, "center")
        p.tile(
            x,
            115,
            64,
            18,
            f"{count} transfers",
            FOG if i == 0 else LIGHT,
            INK,
            True,
            8.9,
        )
    return p


def layouts(data):
    """Separate the cost of a layout conversion from the effect of changing reuse."""
    p = Plate(199)
    p.title(1, 7, "a", "How far apart are two keys for one head?")
    p.text(395, 7, "Time per image on H20", 9, INK, True, "right")
    times = {
        (r["writer"], r["reader"]): float(r["median_ms"]) for r in table("h20_layout")
    }
    p.text(1, 23, "Write by", 8.6, GRAY, True)
    p.text(65, 23, "Each block holds 64 elements", 8.4, GRAY)
    for x, lab in [(261, "Stride"), (311, "Read by head"), (368, "By token")]:
        p.text(x, 23, lab, 8.4, GRAY, True, "center")
    for i, kind in enumerate(("head", "token")):
        y = 39 + 21 * i
        p.text(1, y, kind.title(), 9.2, INK, True)
        stride = [1, 16][i]
        for j in range(17):
            x = 38 + j * 11.6
            active = j in (0, stride)
            p.box(x, y - 6.5, 10.8, 13, BLUE if active else LIGHT if j % 2 else FOG)
            if active:
                p.text(x + 5.4, y, str(j // stride), 8.7, WHITE, True, "center")
        p.text(261, y, f"{64 * stride:,}", 9, INK, True, "center")
        for j, read in enumerate(("head", "token")):
            same = i == j
            p.tile(
                284 + 56 * j,
                y - 8,
                54,
                16,
                f"{times[kind, read]:.2f} ms",
                LIGHT if same else ROSE,
                BLUE if same else RED,
                True,
                8.9,
            )
    p.text(1, 79, "Blue blocks mark the same two keys in memory.", 8.9, BLUE, True)
    p.text(395, 79, "Pink cells include a layout conversion.", 8.9, RED, True, "right")
    p.line(1, 89, 395, 89)
    p.title(1, 101, "b", "How often can later steps reuse a row?")
    p.dot(230, 101, 3, WHITE, INK)
    p.text(237, 101, "New patch", 8.4, GRAY)
    p.box(291, 98, 7, 6, BLUE)
    p.text(303, 101, "Earlier row available", 8.4, GRAY)
    for i, groups in enumerate(((1, 1, 2, 1), (1, 2, 1, 1))):
        x = i * 124 + 1
        p.text(
            x, 119, ["Pair drawn at step 3", "Pair drawn at step 2"][i], 9.2, INK, True
        )
        p.text(x, 133, "Step", 8.5, GRAY)
        p.line(x + 26, 157, x + 110, 157)
        plan = steps(groups)
        for j, step in enumerate(plan):
            col = x + 36 + 21 * j
            p.text(col, 133, str(j + 1), 8.5, GRAY, False, "center")
            for k in range(step.queries):
                p.dot(col, 151 - k * 7, 2.65, WHITE, INK)
            for k in range(step.past):
                special = i == 1 and j == 3 and k == 3
                p.box(col - 6, 161 + 6 * k, 12, 5, RED if special else BLUE)
        s = counts(groups)
        p.text(x, 191, f"{s['visits']} visits", 9.6, BLUE, True)
        p.text(x + 42, 191, f"{s['allowed']} pairs", 8.7, GRAY)
    p.line(243, 112, 243, 198)
    a, b = data["schedules"]["reuse"]["arms"]
    p.text(255, 119, "Across 20 steps", 9.6, INK, True)
    p.text(255, 136, f"{a['visits']:,} to {b['visits']:,} visits", 11.2, BLUE, True)
    p.text(
        255,
        152,
        f"{(b['visits'] / a['visits'] - 1):.0%} more opportunities",
        9.2,
        BLUE,
        True,
    )
    p.text(255, 164, "to reuse earlier rows", 9.2, BLUE, True)
    p.text(255, 179, f"{a['allowed']:,} attention pairs", 8.8, GRAY)
    p.text(255, 191, "in either schedule", 8.8, GRAY)
    return p


def timeline(data):
    """Plot profiled activity and unprofiled times on independent, labeled axes."""
    p = Plate(187)
    p.title(1, 7, "a", "What keeps the GPU busy?")
    p.text(395, 7, "H20   /   three traces per mode", 8.9, GRAY, False, "right")
    x0, scale = 71, 0.754
    keys = ("prepared", "step_graph", "whole_graph")
    for t in (0, 50, 100, 150, 200):
        x = x0 + scale * t
        p.text(x, 21, str(t), 8.3, GRAY, False, "center")
        p.line(x, 28, x, 79)
    p.text(241, 21, "ms", 8.3, GRAY, False, "right")
    for x, name in ((287, "Kernels"), (345, "Gaps >10 µs"), (395, "Active")):
        p.text(x, 21, name, 8.5, GRAY, True, "right")
    for mode, r, left, right in activity():
        if mode not in keys:
            continue
        y = 28 + keys.index(mode) * 18 + 5 * r["trace"]
        # Integrate the union of event intervals, including partial bins at both edges.
        edges = (
            np.minimum(np.arange(0, r["window_ms"] + 0.5, 0.5), r["window_ms"]) * 1e6
        )
        k = np.searchsorted(right, edges)
        total = np.r_[0, (right - left).cumsum()][k] + np.maximum(
            0, edges - np.r_[left, np.inf][k]
        )
        fraction = np.diff(total) / np.diff(edges)
        color = 1 + fraction[:, None] * (np.array(mpl.colors.to_rgb(BLUE)) - 1)
        p.ax.imshow(
            np.clip(color[None, :, :], 0, 1),
            extent=(x0, x0 + scale * r["window_ms"], y + 4, y),
            aspect="auto",
            interpolation="none",
            zorder=2,
        )
    for i, (key, name) in enumerate(
        zip(keys, ("Prepared", "Step replay", "One graph"))
    ):
        y = 35 + 18 * i
        values = data["profiles"][key]
        p.text(1, y, name, 9.2, INK, True)
        p.text(287, y, f"{values['kernels']:,.0f}", 9.1, GRAY, False, "right")
        p.text(
            345,
            y,
            f"{values['gaps_10us']:,.0f}",
            9.6,
            RED if i == 0 else BLUE,
            True,
            "right",
        )
        p.text(395, y, f"{values['busy_pct']:.1f}%", 9.6, BLUE, True, "right")
    p.line(1, 83, 395, 83)
    p.title(1, 94, "b", "How long does one image take?")
    p.text(
        395,
        94,
        "Profiling off   /   six process medians per row",
        8.6,
        GRAY,
        False,
        "right",
    )
    x0, scale = 87, 0.806
    mark = x0 + 100 * scale
    p.box(x0, 114, mark - x0, 72, FOG)
    for t in (0, 200):
        p.line(x0 + t * scale, 114, x0 + t * scale, 186)
        p.text(x0 + t * scale, 107, str(t), 8.4, GRAY, False, "center")
    p.text(mark, 107, "100 ms budget", 8.5, RED, True, "center")
    p.text(342, 107, "Time (ms)", 8.6, GRAY, True, "right")
    p.text(395, 107, "Setup (s)", 8.6, GRAY, True, "right")
    for i, (key, name) in enumerate(
        [
            ("ordinary_normal", "Eager, cached"),
            ("ordinary", "Eager, uncached"),
            ("prepared", "Prepared"),
            ("compile", "Compiled"),
            ("step_graph", "Step replay"),
            ("whole_graph", "One graph"),
        ]
    ):
        r = data["execution"]["modes"][key]
        y = 120 + i * 12
        col = BLUE if i >= 4 else INK
        p.text(1, y, name, 8.9, col, i >= 4)
        p.box(x0, y - 3.4, r["ms"] * scale, 6.8, MID if i >= 4 else LIGHT)
        for j, v in enumerate(r["campaign_ms"]):
            p.dot(x0 + v * scale, y + 1.46 * (j - 2.5), 1.25, col)
        p.text(342, y, f"{r['ms']:.2f}", 9.2, col, True, "right")
        p.text(395, y, f"{r['setup_s']:.2f}", 8.9, col, False, "right")
    p.line(mark, 114, mark, 186, RED, 1.05, "--")
    return p


def regroup(data):
    """Show how shifting group boundaries changes what a position can see."""
    p = Plate(136)
    a, b = data["schedules"]["reuse"]["arms"]
    before, after = context(a["groups"]), context(b["groups"])
    change = after - before
    rank = np.argsort(document("illustration")["spatial_order"]).reshape(16, 16)
    focus = int(np.argmax(change))
    r, c = np.argwhere(rank == focus)[0]
    tiger = photographs()[:, -384:]
    p.title(1, 7, "a", "One patch, two contexts")
    for i, (n, name) in enumerate(
        ((before[focus], "Small first"), (after[focus], "Large first"))
    ):
        x = 1 + 89 * i
        y = 30
        side = 81
        cell = side / 16
        p.text(x + side / 2, 21, name, 9.2, INK, True, "center")
        p.photo(tiger, x, y, side, side)
        for u, v in np.ndindex(rank.shape):
            pos = rank[u, v]
            if pos >= n:
                p.box(x + v * cell, y + u * cell, cell, cell, "#DDE6EF", WHITE, 0.25)
            elif pos >= before[focus]:
                p.box(x + v * cell, y + u * cell, cell, cell, "none", WHITE, 1.2)
                p.box(x + v * cell, y + u * cell, cell, cell, "none", "#1168B4", 0.9)
        p.box(x + c * cell - 1, y + r * cell - 1, cell + 2, cell + 2, RED, WHITE, 1.1)
        p.text(
            x + side / 2,
            121,
            f"{n} visible patches",
            9,
            BLUE,
            True,
            "center",
            fallback_size=7.05,
        )
    p.line(178, 1, 178, 134)
    p.title(186, 7, "b", "All 256 predictions")
    p.text(
        186, 22, "Earlier patches gained or lost with large groups first", 8.65, GRAY
    )
    x0, w = 205, 189 / 256
    for v in (-15, 0, 15):
        p.text(x0 - 4, 56 - 1.55 * v, f"{v:+}" if v else "0", 8, GRAY, False, "right")
        p.line(x0, 56 - 1.55 * v, 394, 56 - 1.55 * v, GRID if v else GRAY)
    for j, v in enumerate(change):
        p.box(x0 + j * w, 56, w, -1.55 * v, BLUE if v > 0 else RED)
    x = x0 + (focus + 0.5) * w
    p.dot(x, 56 - 1.55 * change[focus], 2.5, BLUE)
    p.text(
        x - 5,
        31,
        f"+{change[focus]}",
        8.2,
        BLUE,
        True,
        "right",
        bbox=dict(fc=WHITE, ec="none", pad=0.1),
    )
    p.text(x0, 91, "1", 8.4, GRAY)
    p.text(300, 91, "Prediction order", 8.4, GRAY, False, "center")
    p.text(394, 91, "256", 8.4, GRAY, False, "right")
    start = 186
    for sign, color, label in [
        (1, BLUE, "see more"),
        (-1, RED, "see fewer"),
        (0, GRAY, "same"),
    ]:
        total = int(np.sum(np.sign(change) == sign))
        width = 209 * total / len(change)
        p.tile(start, 101, width - 0.8, 14, str(total), color, WHITE, True, 9.2)
        p.text(start + width / 2, 124, label, 8.8, color, True, "center")
        start += width
    return p


def sweep(data):
    """Show the quality estimates at each measured step count and the cost of each writer."""
    p = Plate(116)
    trials = data["sweep"][:4]
    budget = trials[1]["released"]

    def x(ms):
        return 26 + (ms - 110) * 0.90

    def y(fid):
        return 90 - (fid - 2.32) * 265

    p.text(1, 7, "FID-50K", 9.2, INK, True)
    p.text(48, 7, "Lower is better", 8.8, GRAY)
    for col, marker, label, x0 in [
        (BLUE, "o", "Range", 141),
        (GRAY, "s", "Released", 191),
    ]:
        p.ax.plot(x0, 7, ls="none", marker=marker, ms=5.4, mfc=col, mec=WHITE, mew=0.3)
        p.text(x0 + 6, 7, label, 8.7, col, True)
    p.box(x(110), 17, x(budget) - x(110), 73, FOG)
    p.line(x(budget), 16, x(budget), 91, RED, 0.85, (0, (3, 2)))
    p.text(x(budget) + 5, 25, f"{budget:.0f} ms budget", 8.9, RED, True)
    for fid in (2.35, 2.45, 2.55):
        p.text(22, y(fid), f"{fid:.2f}", 8.45, GRAY, False, "right")
        p.line(x(110), y(fid), x(350), y(fid), GRID, 0.45)
    for t in (125, 175, 225, 275, 325):
        p.text(x(t), 97, str(t), 8.5, GRAY, False, "center")
    p.text(132, 111, "Time per image (ms)", 9.15, INK, True, "center")
    for key, col, marker, ls in [
        ("released", GRAY, "s", "--"),
        ("range_ms", BLUE, "o", "-"),
    ]:
        points = [(x(r[key]), y(r["reported_fid"])) for r in trials]
        p.ax.plot(
            *zip(*points),
            color=col,
            ls=ls,
            zorder=2.3 if key == "released" else 2.1,
            lw=1.3,
            marker=marker,
            ms=5.7,
            mec=WHITE,
            mew=0.6,
        )
        for i, (a, b) in enumerate(points):
            if key == "range_ms" and i == 1:
                p.dot(a, b, 6.2, "none", BLUE)
            dx, dy = (
                [(11, -3), (-13, 6), (-2, -10), (13, 4)]
                if key == "range_ms"
                else [(11, -3), (8, -10), (5, -9), (-1, -10)]
            )[i]
            p.text(a + dx, b + dy, str(trials[i]["steps"]), 8.65, col, True, "center")
    p.line(251, 1, 251, 115)
    p.text(260, 7, f"Within {budget:.0f} ms?", 9.5, INK, True)
    for a, name in [(273, "Steps"), (315, "Range"), (370, "FID-50K")]:
        p.text(a, 24, name, 8.9, GRAY, True, "center")
    for i, r in enumerate(trials):
        cy = 40 + i * 21
        focus = r["steps"] == 20
        fits = r["range_ms"] <= budget
        p.box(257, cy - 9, 138, 18, BLUE if focus else FOG if fits else ROSE)
        for a, s in [
            (273, str(r["steps"])),
            (315, f"{r['range_ms']:.1f} ms"),
            (370, f"{r['reported_fid']:.4f}"),
        ]:
            p.text(
                a, cy, s, 9.2, WHITE if focus else INK if fits else RED, focus, "center"
            )
    return p


def batch(data):
    """Pair the timing rounds and compare throughput with waiting time for the entire batch."""
    p = Plate(159)
    p.title(1, 7, "a", "One image at a time")
    p.title(152, 7, "b", "How long does a batch take?")
    p.line(144, 1, 144, 158)
    sample = rows("reader_sweep.csv")
    names = (
        ("contiguous", "PyTorch", BLUE, "o"),
        ("query_buffer_triton", "Direct", MID, "s"),
        ("fused_query", "Fused", RED, "^"),
    )

    def times(key, n):
        return {
            int(r["block"]): float(r["ms_per_image"])
            for r in sample
            if int(r["batch"]) == n and r["implementation"] == key
        }

    def symbol(x, y, marker, c, r=4.8):
        p.ax.plot(
            x, y, ls="none", marker=marker, ms=r, mfc=c, mec=WHITE, mew=0.4, zorder=3
        )

    control, fused = times("contiguous", 1), times("fused_query", 1)
    if control.keys() != fused.keys():
        raise ValueError("Missing paired timing round")
    p.text(1, 23, "Time saved by fusion (ms)", 9.05, GRAY)
    zero = 113
    p.line(2, zero, 140, zero, GRAY, 0.8)
    for j, block in enumerate(sorted(control)):
        saving = control[block] - fused[block]
        h = saving * 3.28
        x = 11.5 + 19.6 * j
        c = BLUE if saving > 0 else RED
        p.box(x - 6.8, zero - max(h, 0), 13.6, abs(h), c)
        p.text(
            x,
            zero - h - (6.6 if h > 0 else -6.6),
            f"{saving:.1f}".replace("-", "−"),
            8.35,
            c,
            True,
            "center",
        )
        p.text(x, 139, str(block), 8.6, GRAY, False, "center")
    p.text(70, 153, "Paired round", 9, INK, True, "center")
    p.text(152, 23, "Images per second", 8.8, GRAY)
    for j, (_, name, c, marker) in enumerate(names):
        a = [249, 304, 356][j]
        symbol(a, 23, marker, c, 5.6)
        p.text(a + 6, 23, name, 8.65, INK)

    def coord(wait, rate):
        return 171 + (wait - 265) * 0.33, 128 - (rate - 45) * 2.26

    for rate in (50, 60, 70, 80):
        x, y = coord(265, rate)
        p.text(166, y, str(rate), 8.5, GRAY, False, "right")
        p.line(x, y, 274 if rate == 50 else 393, y, GRID, 0.5)
    for time in (300, 450, 600, 750, 900):
        p.text(coord(time, 45)[0], 139, str(time), 8.6, GRAY, False, "center")
    p.text(281, 153, "Time to return the batch (ms)", 9, INK, True, "center")
    for key, name, col, marker in reversed(names):
        curve = {}
        for n in (16, 24, 32, 40, 48, 64):
            ms = np.median(list(times(key, n).values()))
            x, y = coord(n * ms, 1000 / ms)
            curve[n] = (x, y)
            symbol(x, y, marker, col, 5.75)
            if key == "contiguous":
                p.text(
                    x - 1,
                    y - (8 if n == 40 else 12 if n == 24 else 9),
                    str(n),
                    8.7,
                    BLUE,
                    True,
                    "center",
                    bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.05),
                )
        if key == "contiguous":
            p.ax.plot(*zip(*curve.values()), lw=1.3, color=BLUE, zorder=2)
            t1, t2 = [b * np.median(list(times(key, b).values())) for b in (32, 64)]
            gain = 64000 / t2 - 32000 / t1
            p.box(276, 98, 117, 30, FOG)
            p.text(334.5, 106, "From 32 to 64 images", 8.95, INK, True, "center")
            p.text(
                334.5,
                119,
                f"+{gain:.1f} images/s, +{t2 - t1:.0f} ms",
                8.85,
                BLUE,
                True,
                "center",
            )
    return p


def examples(data):
    """Pair the complete disagreement maps with all nine free-sampling observations."""
    p = Plate(147)
    with np.load(
        BytesIO(DATA.joinpath("paired_outputs.npz").read_bytes()), allow_pickle=False
    ) as source:
        rgb, mask = source["rgb"], source["changed"]
    obs = table("paired_sample_agreement")
    dog = {r["reader"]: r for r in obs if r["class"] == "207" and r["seed"] == "0"}
    p.title(1, 7, "a", "One input, four readers")
    p.title(245, 7, "b", "All nine comparisons")
    p.line(238, 1, 238, 146)
    methods = [
        ("PyTorch", None),
        ("Fixed tiles", "fixed_tiles"),
        ("Autotuned", "autotuned_tiles"),
        ("Two kernels", "two_kernel"),
    ]
    for i, (name, key) in enumerate(methods):
        x = 28 + i * 59
        p.text(x, 21, name, 8.97, INK, True, "center")
        p.photo(rgb[i], x - 27, 29, 54, 54)
        count = int(mask[i].sum())
        if key and round(100 * (1 - count / 256)) != int(
            dog[key]["matching_final_tokens_percent"]
        ):
            raise ValueError("Map and token agreement disagree")
        onset = f"Step {dog[key]['first_different_step']}" if key else "Reference"
        p.text(x, 91, onset, 8.85, RED if key else GRAY, True, "center")
        for r, c in np.ndindex(16, 16):
            p.box(
                x - 17.6 + c * 2.2,
                99 + r * 2.2,
                2,
                2,
                RED if mask[i, r, c] else "#DFE9F4",
            )
        p.text(x, 142, f"{count} of 256", 8.65, RED if count else GRAY, True, "center")
    p.text(245, 22, "Final tokens matching PyTorch", 8.7, GRAY)

    def point(step, pct):
        return 272 + (step - 6) * 13.0, 119 - (pct - 50) * 1.65

    for pct in (50, 60, 70, 80, 90, 100):
        x, y = point(6, pct)
        p.text(x - 5, y, f"{pct}%", 8.15, GRAY, False, "right")
        p.line(x, y, 395, y, GRID, 0.5)
    for n in (6, 8, 10, 12, 14, 15):
        x, y = point(n, 50)
        p.text(x, y + 9, str(n), 8.3, GRAY, False, "center")
    p.text(329, 142, "First differing step", 8.9, INK, True, "center")
    eight = sorted(
        int(t["matching_final_tokens_percent"])
        for t in obs
        if t["first_different_step"] == "8"
    )
    for t in obs:
        step = int(t["first_different_step"])
        pct = int(t["matching_final_tokens_percent"])
        x, y = point(step, pct)
        if step == 8:
            x += (eight.index(pct) - 1.5) * 4.9
        p.dot(x, y, 2.8, RED if t["class"] == "207" else BLUE)
    p.text(314, 96, "4 pairs at step 8", 8.3, INK, True)
    p.arrow(314, 92, 305, 84, GRAY)
    return p


def retained(data):
    """Trace the cost of protecting rows that later RandAR steps can still read."""
    p = Plate(104)
    q = document("randar_quality")
    p.title(1, 7, "a", "Which rows use fusion?")
    p.title(184, 7, "b", "Cost of preserving the cache")
    p.line(176, 1, 176, 103)
    for x, name in [(78, "Retained"), (140, "Temporary")]:
        p.text(x, 26, name, 8.9, GRAY, True, "center")
    for i, name in enumerate(["Full", "Selective"]):
        top = 35 + i * 22
        p.text(1, top + 9, name, 9.15, RED if not i else BLUE, True)
        p.tile(
            48,
            top,
            60,
            18,
            "Fused" if not i else "Original",
            LIGHT if not i else BLUE,
            BLUE if not i else WHITE,
            True,
        )
        p.tile(110, top, 60, 18, "Fused", LIGHT, BLUE, True)
    count = q["16"]["replay"]["selective_fused"]["cache_rows_compared"]
    p.text(1, 87, "With selective fusion, all", 8.95, GRAY)
    p.text(1, 98, f"{count} checked rows matched exactly.", 8.95, INK, True)
    p.text(184, 22, "Mean absolute error in token scores", 9, GRAY)

    def point(t, e):
        return 212 + (t - 42) * 2.14, 81 - (e - 0.02) * 1235

    for score in [0.02, 0.03, 0.04, 0.05]:
        a, b = point(42, score)
        p.text(a - 5, b, f"{score:.2f}", 8.6, GRAY, False, "right")
        p.line(a, b, 394, b, GRID, 0.5)
    for t in (50, 70, 90, 110):
        p.text(point(t, 0)[0], 88, str(t), 8.45, GRAY, False, "center")
    p.text(300, 99, "Time per image (ms)", 9, INK, True, "center")
    for n in ["24", "16"]:
        values = data["randar"][n]["ms"]
        pairs = [
            point(values[k], q[n]["replay"][k]["logit_mean_err"])
            for k in ("fused", "selective_fused")
        ]
        (x, y), (a, b) = pairs
        p.ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (a, b),
                arrowstyle="-|>",
                color=GRAY,
                shrinkA=4,
                shrinkB=4,
                lw=1.25,
                mutation_scale=9,
                zorder=2,
            )
        )
        p.ax.plot(x, y, marker="s", ms=5.8, mfc=RED, mec=WHITE, mew=0.4, zorder=3)
        p.dot(a, b, 3.25, BLUE)
        p.text(
            x + (-3 if n == "24" else 5), 33, f"Batch {n}", 8.65, RED, True, "center"
        )
        delta = values["selective_fused"] - values["fused"]
        p.text(
            (x + a) / 2 + (-14 if n == "24" else 19),
            (y + b) / 2 + (8 if n == "24" else -8),
            f"+{delta:.1f} ms",
            8.8,
            INK,
            True,
            "center",
            bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.55),
        )
    return p


def edits(data):
    """Compare the time to find a useful program with the time its two edits save."""
    p = Plate(157)
    p.title(1, 7, "a", "When do gains appear?")
    p.title(203, 7, "b", "Which edit saves more time?")
    p.line(195, 1, 195, 156)
    p.text(1, 23, "Latency saved vs. enumeration (%)", 8.9, GRAY)
    events = table("h20_search_frontier")
    runs = data["search"]["runs"]
    traces = []
    for run in runs:
        trace = [
            (float(r["elapsed_s"]), float(r["best_correct_ms"]))
            for r in events
            if r["policy"] == "whole"
            and int(r["seed"]) == run["seed"]
            and r["best_correct_ms"]
        ]
        traces.append(sorted(trace))
    first = max(r[0][0] for r in traces)
    times = sorted({t for r in traces for t, _ in r if t >= first})
    control = data["search"]["enumeration_ms"]
    cut = np.median([run["cutoff_s"] for run in runs])
    saving = [
        100
        * (
            1
            - np.median([min(ms for t, ms in r if t <= now) for r in traces]) / control
        )
        for now in times
    ]

    def x(time):
        return 18 + time * 0.73

    def y(rate):
        return 123 - 8.5 * rate

    xs = [x(t) for t in times]
    ys = [y(s) for s in saving]
    p.ax.fill_between(xs, ys, y(0), step="post", color=LIGHT, lw=0)
    for v in (0, 5, 10):
        p.text(13, y(v), str(v), 8.6, GRAY, False, "right")
        p.line(
            18,
            y(v),
            x(cut) - 15 if v == 10 else x(cut) - 40 if v == 5 else 189,
            y(v),
            GRID,
            0.55,
        )
        if v:
            p.line(x(cut) + (15 if v == 10 else 0), y(v), 189, y(v), GRID, 0.55)
    p.ax.step(xs, ys, where="post", lw=1.7, color=BLUE)
    p.line(x(cut), 33, x(cut), 123, RED, 1.0, "--")
    p.text(x(cut) - 4, 75, "All eight", 8.6, RED, True, "right")
    p.text(x(cut) - 4, 86, "timed", 8.6, RED, True, "right")
    p.text(x(cut) - 4, 97, f"({cut:.0f} s)", 8.6, RED, False, "right")
    for t, metric, dy, c in [
        (cut, "equal_time_ms", -9, RED),
        (times[-1], "final_ms", 12, BLUE),
    ]:
        val = 100 * (1 - data["search"][metric] / control)
        p.dot(x(t), y(val), 3.1, c)
        p.text(
            x(t),
            y(val) + dy,
            f"{val:.1f}%",
            9.25,
            c,
            True,
            "center" if c == RED else "right",
        )
    for t in [0, 50, 100, 150, 200]:
        p.text(x(t), 133, str(t), 8.5, GRAY, False, "center")
    p.text(101, 150, "Elapsed search time (s)", 9, INK, True, "center")
    p.text(203, 23, "Step 15", 8.7, GRAY, True)
    p.text(325, 23, "Cache slots 123–158", 8.8, GRAY, False, "center")
    p.text(203, 41, "Before", 8.85, INK, True)
    p.tile(250, 32, 71, 18, "18 tokens", LIGHT, BLUE, True)
    p.tile(324, 32, 71, 18, "18 markers", ROSE, RED, True)
    p.text(203, 61, "After", 8.85, INK, True)
    p.tile(250, 53, 145, 17, "One write for all 36 rows", BLUE, WHITE, True)
    p.text(203, 84, "Saved per image", 8.9, INK, True)
    for col, name in enumerate(["H20", "L40S"]):
        p.text(300 + col * 63, 84, name + " (ms)", 8.6, GRAY, True, "center")
    h20 = {r["edit"]: r for r in table("h20_edit_ablations")}
    l40 = table("l40s_ablation")
    for i, (edit, field, label) in enumerate(
        [
            ("cache write", "write_ms", "One write"),
            ("CPU scheduling", "scheduling_ms", "CPU schedule"),
            ("both", "both_ms", "Both edits"),
        ]
    ):
        cy = 94 + i * 21
        p.text(203, cy + 9, label, 8.95, INK, i == 2)
        a, b = [float(h20[edit][f"{which}_ms_saved"]) for which in ("min", "max")]
        v = [float(r[field]) for r in l40]
        for j, (lo, hi) in enumerate([(a, b), (min(v), max(v))]):
            p.tile(
                269 + 63 * j,
                cy,
                61,
                18,
                f"{lo:.2f}–{hi:.2f}",
                [LIGHT, FOG, BLUE][i],
                WHITE if i == 2 else INK,
                i == 2,
                8.7,
            )
    return p


def transfer(data):
    """Compare the same two readers across both models on H20 and two A100 variants."""
    p = Plate(103, width=187)
    trials = table("reader_transfer_batch16") + rows("reader_transfer_batch24.csv")
    times = {
        (r["generator"], r["gpu"], int(r["batch"])): (
            float(r["direct_ms"]),
            float(r["fused_ms"]),
        )
        for r in trials
    }
    for n, t in data["randar"].items():
        times["RandAR", "H20", int(n)] = (t["ms"]["direct"], t["ms"]["fused"])
    p.text(1, 6, "Time with fusion vs. direct reading", 9.75, INK, True)
    for x, label in [(1, "Model"), (40, "GPU"), (115, "Batch 16"), (163, "Batch 24")]:
        p.text(x, 22, label, 8.7, GRAY, True, "left" if x < 90 else "center")
    for i, (model, gpu) in enumerate(
        [
            ("LPD", "H20"),
            ("LPD", "A100 PCIe"),
            ("RandAR", "H20"),
            ("RandAR", "A100 SXM4"),
        ]
    ):
        y = 38 + i * 17.2 + (3 if i > 1 else 0)
        if i % 2 == 0:
            p.text(1, y + 8.5, model, 8.95, INK, True)
        p.text(40, y, gpu, 8.45, INK)
        for x, n in [(115, 16), (163, 24)]:
            a, b = times[model, gpu, n]
            change = 100 * (b / a - 1)
            color = (
                ROSE
                if change > 0
                else FOG
                if change > -10
                else LIGHT
                if change > -25
                else BLUE
            )
            fg = RED if change > 0 else WHITE if color == BLUE else INK
            p.tile(
                x - 23,
                y - 7.7,
                46,
                15.4,
                f"{change:+.1f}%".replace("-", "−"),
                color,
                fg,
                True,
                9.4,
            )
    p.line(1, 65.3, 186, 65.3)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--formats", nargs="+", choices=["pdf", "png", "svg"], default=["pdf", "svg"]
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = analyze()
    with mpl.rc_context(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
            "svg.hashsalt": "mind-the-cache",
        }
    ):
        for name, draw in [
            ("cache_write", addresses),
            ("overview", overview),
            ("paths", readers),
            ("matched_schedules", layouts),
            ("replay", timeline),
            ("regroup", regroup),
            ("step_budget", sweep),
            ("reader_batch", batch),
            ("figure6_golden_retriever", examples),
            ("randar_saved_key", retained),
            ("program_edits", edits),
            ("reader_transfer", transfer),
        ]:
            draw(data).save(args.out, name, args.formats)


if __name__ == "__main__":
    main()
