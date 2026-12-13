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
from mind_the_cache.results.studies import DATA, activity, analyze, context, counts, document, table

INK, BLUE, MID, LIGHT = "#132E4C", "#215B92", "#648CB6", "#CBDEF2"
RED, ROSE, GRAY = "#AB3449", "#F8DDE3", "#465D74"
FOG, GRID, WHITE = "#EFF4FA", "#C7D5E5", "#FFFFFF"
WIDTH = 396


class Plate:
    """Lay out vector elements in points at the final print width."""

    def __init__(self, height):
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.set_axis_off()

    def text(self, x, y, s, size=9, color=INK, bold=False, ha="left", **options):
        # Keep labels within their allotted width when DejaVu Sans is the fallback.
        font = mpl.font_manager.findfont(mpl.font_manager.FontProperties(family=["sans-serif"]))
        if "DejaVuSans" in font:
            size *= 0.90
        self.ax.text(
            x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", ha=ha, va="center", **options
        )

    def line(self, x, y, x2, y2, color=GRID, lw=0.7, ls="-"):
        self.ax.plot([x, x2], [y, y2], linewidth=lw, color=color, ls=ls, solid_capstyle="butt", zorder=1.5)

    def arrow(self, x, y, x2, y2, color=GRAY):
        self.ax.add_patch(
            FancyArrowPatch(
                (x, y), (x2, y2), arrowstyle="-|>", linewidth=0.95, mutation_scale=8, shrinkA=0, shrinkB=0, color=color
            )
        )

    def box(self, x, y, w, h, color=FOG, edge="none", lw=0.5):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=edge, lw=lw))

    def title(self, x, y, n, title):
        self.ax.add_patch(Circle((x + 5.7, y), 5.7, facecolor=INK))
        self.text(x + 5.7, y, n, 8.5, WHITE, True, "center")
        self.text(x + 15, y, title, 10.1, INK, True)

    def dot(self, x, y, r, color=INK, edge=WHITE):
        self.ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=edge, lw=0.5, zorder=2))

    def tile(self, x, y, w, h, label, bg=FOG, fg=INK, bold=False, size=9):
        self.box(x, y, w, h, bg)
        self.text(x + w / 2, y + h / 2, label, size, fg, bold, "center")

    def photo(self, array, x, y, w, h):
        self.ax.imshow(
            array, extent=(x, x + w, y + h, y), origin="upper", interpolation="none", aspect="auto", zorder=0
        )

    def save(self, out, name, formats):
        for fmt in formats:
            meta = {"Date": None} if fmt == "svg" else {"CreationDate": None} if fmt == "pdf" else {}
            self.fig.savefig(out / f"{name}.{fmt}", dpi=240, metadata=meta)
        plt.close(self.fig)


def overview(data):
    """Follow a position in the released order as its cache row changes roles."""
    p = Plate(304)
    order = document("illustration")
    rank = np.argsort(order["spatial_order"]).reshape(16, 16)
    sizes = order["group_sizes"]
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
        r, c = np.argwhere(rank == 148)[0]
        p.box(x + c * 4.38 - 1.45, 31 + r * 4.38 - 1.45, 7, 7, "none", INK, 1.05)
    p.text(198, 22, "18 positions, one range of addresses", 9.6, INK, True, "center")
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
    p.text(395, 121, "Same slots, new content", 8.8, GRAY, False, "right")
    for j, (x, w, slots) in enumerate(
        ((49, 94, "0–122"), (145, 84, "123–140"), (231, 80, "141–158"), (313, 82, "159–177"))
    ):
        p.text(x + w / 2, 135, "Slots " + slots, 8.4, GRAY, j == 2, "center")
        for k in range(2):
            label, bg, fg = (
                ("Earlier tokens", LIGHT, INK)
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
    p.line(1, 182, 395, 182)
    p.line(200, 188, 200, 240)
    p.title(1, 194, 3, "Avoid a temporary copy")
    for x, w, lab, bg, fg in [
        (2, 46, "Project", LIGHT, INK),
        (65, 56, "Copy", ROSE, RED),
        (138, 53, "Attend", LIGHT, INK),
    ]:
        p.box(x, 206, w, 13, bg)
        p.text(x + w / 2, 212.5, lab, 8.7, fg, True, "center")
    p.arrow(50, 212, 63, 212)
    p.arrow(123, 212, 136, 212)
    p.box(2, 223, 189, 14, BLUE)
    p.text(96.5, 230, "One kernel projects and attends", 8.7, WHITE, True, "center")
    p.title(210, 194, 4, "Skip invisible pairs")
    for r in range(4):
        for c in range(7):
            x, y = 210 + 7.1 * c, 206 + 8 * r
            skip = r < 2 and c >= 5
            p.box(
                x, y, 6.5, 7.2, WHITE if skip else RED if c >= 5 else MID if c >= 3 else LIGHT, GRID if skip else "none"
            )
            if skip:
                p.line(x + 1, y + 6, x + 6, y + 1, GRAY, 0.7)
    p.text(267, 210, "Tokens see known content.", 8.6, INK, True)
    p.text(267, 222, "Markers can also see other", 8.6)
    p.text(267, 233, "markers in their group.", 8.6)
    p.line(1, 245, 395, 245)
    p.title(1, 256, 5, "Record the steps and replay them with new inputs")
    p.text(395, 256, "H20  /  20 steps", 8.8, GRAY, False, "right")
    times = data["execution"]["modes"]
    for i, (mode, label, color) in enumerate(
        (
            ("ordinary_normal", "Eager PyTorch", GRAY),
            ("prepared", "Prepared steps", MID),
            ("step_graph", "Step replay", BLUE),
        )
    ):
        y = 272 + 13 * i
        p.text(1, y, label, 9, INK, True)
        latency = times[mode]["ms"]
        w = 216 * latency / times["ordinary_normal"]["ms"]
        p.box(89, y - 3.7, w, 7.4, color)
        p.text(96 + w, y, f"{latency:.2f} ms", 9.6, INK, True)
    p.text(395, 288, f"{times['ordinary_normal']['ms'] / times['step_graph']['ms']:.2f}×", 14, BLUE, True, "right")
    p.text(395, 299, "vs. eager", 8.4, BLUE, False, "right")
    return p


def photographs():
    """The four panels in the submitted illustration, in spatial order."""
    with Image.open(BytesIO(DATA.joinpath("poster_tiger.jpeg").read_bytes())) as strip:
        if strip.size != (1584, 427):
            raise ValueError("The four poster panels and their labels must measure 1584 by 427 pixels.")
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
        p.text(x + side, 104, f"{ends[step - 1]}/{len(order)}", 8.8, GRAY, False, "right")
        p.box(x, 111, side, 4, GRID)
        p.box(x, 111, length, 4, BLUE)
        if step == 15:
            for pos in order[first:last]:
                r, c = divmod(pos, 16)
                for col, thick in [(WHITE, 2), (RED, 1)]:
                    p.box(x + c * side / 16, 1 + r * side / 16, side / 16, side / 16, "none", col, thick)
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
        p.text(394, y, f"{np.median(sample):.2f} ms", 9.5, BLUE if j == 2 else INK, j == 2, "right")
        for i, v in enumerate(sample):
            p.box(154 + 35 * i + 8.7 * j, 240, 7.8, -v * 0.145, color)
            if j == 1:
                p.text(166.5 + 35 * i, 249, str(i + 1), 8.6, GRAY, False, "center")
    return p


def readers(data):
    """Count visible pairs and follow only the temporary rows through each implementation."""
    p = Plate(135)
    p.title(1, 7, "a", "Which keys can a row use?")
    p.title(191, 7, "b", "Where do the two markers go?")
    p.line(181, 1, 181, 134)
    for x, name, c in [(68, "Past", GRAY), (101, "New", BLUE), (133, "Markers", RED), (168, "Keys", GRAY)]:
        p.text(x, 25, name, 8.2, c, True, "center")
    for i in range(4):
        y = 34 + i * 15 + (2 if i >= 2 else 0)
        col = BLUE if i < 2 else RED
        p.text(1, y + 6.7, ("Token " if i < 2 else "Marker ") + str(1 + i % 2), 8.6, col, True)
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
    for i, (name, ops) in enumerate(
        [("PyTorch", "2 writes, 2 reads"), ("Direct", "1 write, 1 read"), ("Fused", "No temporary array")]
    ):
        y = 25 + i * 38
        p.text(191, y, name, 9.5, INK, True)
        p.text(395, y, ops, 8.9, GRAY, False, "right")
        if i < 2:
            for x, w, label in [(191, 42, "Project"), (244, 39, "Buffer"), (345, 50, "Attend")]:
                p.tile(x, y + 8, w, 20, label, LIGHT if x == 244 else FOG, BLUE if x == 244 else INK, x == 244)
            p.arrow(234, y + 18, 243, y + 18)
            if not i:
                p.tile(295, y + 8, 38, 20, "Cache", ROSE, RED, True)
                p.arrow(284, y + 18, 294, y + 18)
                p.arrow(334, y + 18, 344, y + 18)
            else:
                p.arrow(284, y + 18, 344, y + 18, BLUE)
                p.text(314, y + 11, "Skip copy", 8.2, BLUE, True, "center")
        else:
            p.tile(191, y + 8, 204, 20, "Project and attend in one kernel", BLUE, WHITE, True, 9.3)
    return p


def layouts(data):
    """Separate the cost of a layout conversion from the effect of changing reuse."""
    p = Plate(199)
    p.title(1, 7, "a", "How far apart are two keys for one head?")
    p.text(395, 7, "Time per image on H20", 9, INK, True, "right")
    times = {(r["writer"], r["reader"]): float(r["median_ms"]) for r in table("h20_layout")}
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
        p.text(x, 119, ["Pair drawn at step 3", "Pair drawn at step 2"][i], 9.2, INK, True)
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
    p.text(255, 152, f"{(b['visits'] / a['visits'] - 1):.0%} more opportunities", 9.2, BLUE, True)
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
        edges = np.minimum(np.arange(0, r["window_ms"] + 0.5, 0.5), r["window_ms"]) * 1e6
        k = np.searchsorted(right, edges)
        total = np.r_[0, (right - left).cumsum()][k] + np.maximum(0, edges - np.r_[left, np.inf][k])
        fraction = np.diff(total) / np.diff(edges)
        color = 1 + fraction[:, None] * (np.array(mpl.colors.to_rgb(BLUE)) - 1)
        p.ax.imshow(
            np.clip(color[None, :, :], 0, 1),
            extent=(x0, x0 + scale * r["window_ms"], y + 4, y),
            aspect="auto",
            interpolation="none",
            zorder=2,
        )
    for i, (key, name) in enumerate(zip(keys, ("Prepared", "Step replay", "One graph"))):
        y = 35 + 18 * i
        values = data["profiles"][key]
        p.text(1, y, name, 9.2, INK, True)
        p.text(287, y, f"{values['kernels']:,.0f}", 9.1, GRAY, False, "right")
        p.text(345, y, f"{values['gaps_10us']:,.0f}", 9.6, RED if i == 0 else BLUE, True, "right")
        p.text(395, y, f"{values['busy_pct']:.1f}%", 9.6, BLUE, True, "right")
    p.line(1, 83, 395, 83)
    p.title(1, 94, "b", "How long does one image take?")
    p.text(395, 94, "Profiling off   /   six process medians per row", 8.6, GRAY, False, "right")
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
    for i, (n, name) in enumerate(((before[focus], "Small first"), (after[focus], "Large first"))):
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
        p.text(x + side / 2, 121, f"{n} visible patches", 9, BLUE, True, "center")
    p.line(178, 1, 178, 134)
    p.title(186, 7, "b", "All 256 predictions")
    p.text(186, 22, "Earlier patches gained or lost with large groups first", 8.65, GRAY)
    x0, w = 205, 189 / 256
    for v in (-15, 0, 15):
        p.text(x0 - 4, 56 - 1.55 * v, f"{v:+}" if v else "0", 8, GRAY, False, "right")
        p.line(x0, 56 - 1.55 * v, 394, 56 - 1.55 * v, GRID if v else GRAY)
    for j, v in enumerate(change):
        p.box(x0 + j * w, 56, w, -1.55 * v, BLUE if v > 0 else RED)
    x = x0 + (focus + 0.5) * w
    p.dot(x, 56 - 1.55 * change[focus], 2.5, BLUE)
    p.text(x - 5, 31, f"+{change[focus]}", 8.2, BLUE, True, "right", bbox=dict(fc=WHITE, ec="none", pad=0.1))
    p.text(x0, 91, "1", 8.4, GRAY)
    p.text(300, 91, "Prediction order", 8.4, GRAY, False, "center")
    p.text(394, 91, "256", 8.4, GRAY, False, "right")
    start = 186
    for sign, color, label in [(1, BLUE, "see more"), (-1, RED, "see fewer"), (0, GRAY, "same")]:
        total = int(np.sum(np.sign(change) == sign))
        width = 209 * total / len(change)
        p.tile(start, 101, width - 0.8, 14, str(total), color, WHITE, True, 9.2)
        p.text(start + width / 2, 124, label, 8.8, color, True, "center")
        start += width
    return p


def sweep(data):
    """Compare the two writers and show how much of a fixed budget remains."""
    p = Plate(115)
    trials = data["sweep"][:4]
    budget = trials[1]["released"]
    x0, scale = 37, 0.56
    cut = x0 + scale * budget
    p.text(1, 7, "Steps", 9.1, INK, True)
    p.box(43, 4, 6, 6, BLUE)
    p.text(54, 7, "Range", 8.9, BLUE, True)
    p.dot(99, 7, 3.4, GRAY)
    p.text(106, 7, "Released", 8.9, GRAY, True)
    p.text(253, 7, "Time per image (ms)", 9, INK, True, "right")
    p.text(323, 7, "Time left", 9.1, INK, True, "right")
    p.text(395, 7, "FID-50K", 9.1, INK, True, "right")
    p.text(cut, 22, f"{budget:.0f} ms budget", 8.8, RED, True, "center")
    p.text(323, 22, "with range", 8.5, GRAY, False, "right")
    p.text(395, 22, "Lower is better", 8.5, GRAY, False, "right")
    p.box(x0, 30, cut - x0, 84, FOG)
    for a, b in [(29, 34), (46, 69), (77, 95), (110, 114)]:
        p.line(cut, a, cut, b, RED, 0.85, "--")
    for i, row in enumerate(trials):
        y = 40 + i * 21
        x = x0 + row["range_ms"] * scale
        z = x0 + row["released"] * scale
        delta = budget - row["range_ms"]
        p.text(10, y, str(row["steps"]), 9.4, INK, True)
        p.line(x, y, z, y, MID, 1.8)
        p.box(x - 3.1, y - 3.1, 6.2, 6.2, BLUE)
        p.dot(z, y, 3.5, GRAY)
        p.text(x - 6, y, f"{row['range_ms']:.1f}", 8.75, BLUE, True, "right")
        p.text(z + 6, y, f"{row['released']:.1f}", 8.75, GRAY)
        p.text(
            323,
            y,
            f"{abs(delta):.1f} ms " + ("left" if delta >= 0 else "over"),
            8.95,
            BLUE if delta >= 0 else RED,
            True,
            "right",
        )
        p.text(395, y, f"{row['reported_fid']:.4f}", 9.2, INK, True, "right")
    return p


def batch(data):
    """Separate single-image response times from throughput at larger batches."""
    p = Plate(161)
    p.title(1, 7, "a", "One image")
    p.title(149, 7, "b", "What does batching buy?")
    p.line(141, 1, 141, 160)
    p.text(1, 23, "Time per image (ms)", 8.9, GRAY)
    names = (
        ("contiguous", "PyTorch", BLUE, "o"),
        ("query_buffer_triton", "Direct", MID, "s"),
        ("fused_query", "Fused", RED, "^"),
    )
    sample = rows("reader_sweep.csv")

    def times(key, n):
        return np.asarray(
            [float(r["ms_per_image"]) for r in sample if int(r["batch"]) == n and r["implementation"] == key]
        )

    def symbol(x, y, marker, c, r=4.8):
        p.ax.plot(x, y, ls="none", marker=marker, ms=r, mfc=c, mec=WHITE, mew=0.4, zorder=3)

    def y1(ms):
        return 128 - (ms - 180) * 1.15

    for v in (180, 200, 220, 240, 260):
        y = y1(v)
        p.line(21, y, 137, y, GRID, 0.55)
        p.text(17, y, str(v), 8, GRAY, False, "right")
    for j, (key, name, c, marker) in enumerate(names):
        x = 41 + 38 * j
        values = times(key, 1)
        for i, v in enumerate(values):
            symbol(x + (i - 3) * 3.65, y1(v), marker, c, 4.15)
        m = np.median(values)
        p.text(x, 140, name, 8.55, c, True, "center")
        p.text(x, 153, f"{m:.1f}", 9.4, INK, True, "center")
    p.text(150, 23, "Images per second", 8.8, GRAY)
    for j, (_, name, c, marker) in enumerate(names):
        x = [249, 305, 356][j]
        symbol(x, 23, marker, c, 5)
        p.text(x + 5, 23, name, 8.5, INK)

    def coord(x, y):
        return 175 + (x - 275) * 0.316, 128 - (y - 40) * 2.14

    for y in (40, 50, 60, 70, 80):
        a, b = coord(275, y)
        p.text(a - 5, b, str(y), 8.45, GRAY, False, "right")
        p.line(a, b, 392, b, GRID, 0.52)
    for v in (300, 450, 600, 750, 900):
        x, y = coord(v, 40)
        p.text(x, y + 10, str(v), 8.5, GRAY, False, "center")
    p.text(281, 153, "Milliseconds to return the batch", 9, INK, True, "center")
    for j, (key, name, col, marker) in enumerate(names):
        curve = []
        for n in (16, 24, 32, 40, 48, 64):
            ms = np.median(times(key, n))
            x, y = coord(n * ms, 1000 / ms)
            curve.append((x, y))
            if j == 0:
                dx, dy = {16: (2, -10), 24: (-3, -9), 32: (-2, -9), 40: (-3, -9), 48: (4, -9), 64: (6, -1)}[n]
                p.text(x + dx, y + dy, str(n), 8.35, BLUE, True, "left" if n == 64 else "center")
            symbol(x, y, marker, col, 5.3)
        p.ax.plot(*zip(*curve), lw=1.05, color=col, linestyle=("-", "--", "-")[j], zorder=2)
    p.text(382, 102, "Batch 64", 8.5, BLUE, True, "right")
    p.text(382, 114, "790 ms at 81 images/s", 8.6, BLUE, True, "right")
    x, y = coord(64 * np.median(times("contiguous", 64)), 1000 / np.median(times("contiguous", 64)))
    p.arrow(367, 93, x + 3, y + 6, BLUE)
    return p


def examples(data):
    """Pair the complete disagreement maps with all nine free-sampling observations."""
    p = Plate(147)
    with np.load(BytesIO(DATA.joinpath("paired_outputs.npz").read_bytes()), allow_pickle=False) as source:
        rgb, mask = source["rgb"], source["changed"]
    obs = table("paired_sample_agreement")
    dog = {r["reader"]: r for r in obs if r["class"] == "207" and r["seed"] == "0"}
    p.title(1, 7, "a", "One input, three readers")
    p.title(224, 7, "b", "All nine comparisons")
    p.line(217, 1, 217, 146)
    for j, (i, name, key) in enumerate(
        ((0, "PyTorch", "pytorch"), (2, "Autotuned", "autotuned_tiles"), (3, "Two kernels", "two_kernel"))
    ):
        x = 2 + j * 72
        p.text(x + 33, 21, name, 9, INK, True, "center")
        p.photo(rgb[i], x, 29, 66, 66)
        count = int(mask[i].sum())
        if i and round(100 * (1 - count / 256)) != int(dog[key]["matching_final_tokens_percent"]):
            raise ValueError("Map and token agreement disagree")
        p.text(
            x + 33,
            104,
            "Reference" if not i else f"First at step {dog[key]['first_different_step']}",
            8.45,
            GRAY if not i else RED,
            True,
            "center",
        )
        for r, c in np.ndindex(16, 16):
            p.box(x + c * 2.21, 111 + r * 2.21, 2.02, 2.02, RED if mask[i, r, c] else "#DFE9F4")
        p.text(x + 51, 123, str(count), 10.7, RED if count else GRAY, True, "center")
        p.text(x + 51, 136, "of 256", 8, GRAY, False, "center")
    p.text(225, 22, "Final tokens matching PyTorch", 8.7, GRAY)

    def point(step, pct):
        return 254 + (step - 6) * 14.3, 119 - (pct - 50) * 1.65

    for pct in (50, 60, 70, 80, 90, 100):
        x, y = point(6, pct)
        p.text(x - 5, y, f"{pct}%", 8.15, GRAY, False, "right")
        p.line(x, y, 395, y, GRID, 0.5)
    for n in (6, 8, 10, 12, 14, 15):
        x, y = point(n, 50)
        p.text(x, y + 9, str(n), 8.3, GRAY, False, "center")
    p.text(317, 142, "First differing step", 8.9, INK, True, "center")
    eight = sorted(int(t["matching_final_tokens_percent"]) for t in obs if t["first_different_step"] == "8")
    for t in obs:
        step = int(t["first_different_step"])
        pct = int(t["matching_final_tokens_percent"])
        x, y = point(step, pct)
        if step == 8:
            x += (eight.index(pct) - 1.5) * 4.6
        p.dot(x, y, 2.8, RED if t["class"] == "207" else BLUE)
    p.text(294, 96, "4 pairs at step 8", 8.3, INK, True)
    p.arrow(300, 91, 289, 84, GRAY)
    return p


def retained(data):
    """Show the numerical and time costs of selective fusion in the same H20 study."""
    p = Plate(101)
    q = document("randar_quality")
    p.title(1, 7, "a", "Error in prediction scores")
    p.title(204, 7, "b", "Time per decoded image")
    p.line(198, 1, 198, 101)
    p.text(1, 21, "Mean absolute difference from RandAR", 8.4, GRAY)
    p.text(204, 21, "Milliseconds on H20", 8.45, GRAY)
    for j, (color, name, x) in enumerate(((BLUE, "Full", 297), (RED, "Selective", 335))):
        p.box(x, 18, 6, 6, color)
        p.text(x + 9, 21, name, 8.5, color, True)
    for panel, origin, scale in [(0, 0, 860), (1, 203, 0.395)]:
        p.line(origin + 1, 82, origin + 190, 82, GRAY, 0.65)
        for k, n in enumerate(("16", "24")):
            x = origin + 10 + k * 95
            for j, (reader, col) in enumerate((("fused", BLUE), ("selective_fused", RED))):
                value = q[n]["replay"][reader]["logit_mean_err"] if panel == 0 else data["randar"][n]["ms"][reader]
                left = x + j * 39
                h = scale * value
                p.box(left, 82 - h, 35, h, col)
                p.text(left + 17.5, 76 - h, f"{value:.4f}" if panel == 0 else f"{value:.2f}", 8.5, col, True, "center")
            p.text(x + 37, 93, f"Batch {n}", 9, INK, True, "center")
    return p


def edits(data):
    """Connect the code changes to separate measurements on two GPU families."""
    p = Plate(163)
    p.title(1, 7, "a", "Write both groups at once")
    p.title(207, 7, "b", "Keep group sizes on the CPU")
    p.line(198, 1, 198, 88)
    p.text(1, 24, "Step 15", 8.85, GRAY, True)
    p.text(80, 24, "Slots 123–140", 8.5, GRAY, False, "center")
    p.text(153, 24, "141–158", 8.5, GRAY, False, "center")
    p.text(1, 43, "Before", 8.8, INK, True)
    p.tile(45, 34, 70, 18, "18 tokens", LIGHT, BLUE, True)
    p.tile(118, 34, 70, 18, "18 markers", ROSE, RED, True)
    p.arrow(80, 53, 80, 63, BLUE)
    p.arrow(153, 53, 153, 63, RED)
    p.text(1, 74, "After", 8.8, INK, True)
    p.tile(45, 64, 143, 20, "One write to slots 123–158", BLUE, WHITE, True, 9)
    for j in (0, 1):
        y = 20 + 36 * j
        p.text(208, y + 6, "CPU", 8.3, GRAY, True)
        p.text(208, y + 21, "GPU", 8.3, GRAY, True)
        p.tile(234, y, 37, 13, "Launch", LIGHT, INK, False, 8.25)
        p.tile(234, y + 15, 55, 13, "Step 1", BLUE, WHITE, True, 8.5)
        if not j:
            p.tile(273, y, 63, 13, "Wait for size", ROSE, RED, True, 8.55)
            p.arrow(290, y + 22, 311, y + 13, RED)
        p.tile(339 if not j else 273, y, 37, 13, "Launch", LIGHT, INK, False, 8.25)
        p.tile(339 if not j else 291, y + 15, 55, 13, "Step 2", BLUE, WHITE, True, 8.5)
    p.line(1, 91, 395, 91)
    p.title(1, 103, "c", "Time saved per image (ms)")
    for x, color, name in [(297, BLUE, "H20"), (350, RED, "L40S")]:
        p.line(x, 103, x + 10, 103, color, 3.2)
        p.text(x + 14, 103, name, 8.7, color, True)
    h20 = table("h20_edit_ablations")
    l40 = table("l40s_ablation")
    for v in (0, 5, 10, 15):
        x = 89 + 10 * v
        p.line(x, 111, x, 159)
        p.text(x, 115, str(v), 8.35, GRAY, False, "center", bbox=dict(facecolor=WHITE, edgecolor="none", pad=0.1))
    for i, (name, col) in enumerate(
        (("One write", "write_ms"), ("CPU scheduling", "scheduling_ms"), ("Both edits", "both_ms"))
    ):
        y = 127 + 14 * i
        p.text(1, y, name, 8.75, INK, i == 2)
        a, b = [float(h20[i][f"{which}_ms_saved"]) for which in ("min", "max")]
        values = [float(r[col]) for r in l40]
        for j, (low, high, color, end) in enumerate(((a, b, BLUE, 335), (min(values), max(values), RED, 395))):
            z = y + 2.5 * (2 * j - 1)
            p.line(89 + 10 * low, z, 89 + 10 * high, z, color, 3)
            for v in (low, high):
                p.line(89 + 10 * v, z - 2, 89 + 10 * v, z + 2, color, 0.9)
            p.text(end, y, f"{low:.2f}–{high:.2f}", 8.75, color, i == 2, "right")
    return p


def transfer(data):
    """Compare the same two readers across both models on H20 and two A100 variants."""
    p = Plate(101)
    trials = table("reader_transfer_batch16") + rows("reader_transfer_batch24.csv")
    times = {(r["generator"], r["gpu"], int(r["batch"])): (float(r["direct_ms"]), float(r["fused_ms"])) for r in trials}
    for n, t in data["randar"].items():
        times["RandAR", "H20", int(n)] = (t["ms"]["direct"], t["ms"]["fused"])
    p.text(1, 7, "Fusion vs. direct reading", 9.8, INK, True)
    p.text(395, 7, "Change in time per decoded image", 9.2, GRAY, False, "right")
    for x, col, label in [(1, BLUE, "Faster"), (51, RED, "Slower")]:
        p.box(x, 18, 6, 6, col)
        p.text(x + 10, 21, label, 8.7, col, True)
    for x, n in [(186, 16), (334, 24)]:
        p.text(x - 8, 21, f"{n} images", 9.1, INK, True, "center")
        p.line(x, 29, x, 99, GRAY, 0.7)
        for v in (-40, -20):
            p.ax.plot([x + v * 1.75] * 2, [29, 99], c=GRID, lw=0.55, zorder=0)
    for i, (model, gpu) in enumerate(
        [("LPD", "H20"), ("LPD", "A100 PCIe"), ("RandAR", "H20"), ("RandAR", "A100 SXM4")]
    ):
        y = 37 + i * 18
        p.text(1, y, model, 9.1, INK, True)
        p.text(44, y, gpu, 8.8, GRAY)
        for x, n in [(186, 16), (334, 24)]:
            a, b = times[model, gpu, n]
            change = 100 * (b / a - 1)
            color = BLUE if change < 0 else RED
            p.box(x, y - 4.9, change * 1.75, 9.8, color)
            p.text(x + 58, y, f"{change:+.1f}%".replace("-", "−"), 9.2, color, True, "right")
    p.line(1, 64, 395, 64)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=["pdf", "png", "svg"], default=["pdf", "svg"])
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
