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
        self.offset = 0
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
            y + self.offset,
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
            [y + self.offset, y2 + self.offset],
            linewidth=lw,
            color=color,
            ls=ls,
            solid_capstyle="butt",
            zorder=1.5,
        )

    def arrow(self, x, y, x2, y2, color=GRAY):
        self.ax.add_patch(
            FancyArrowPatch(
                (x, y + self.offset),
                (x2, y2 + self.offset),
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
            Rectangle((x, y + self.offset), w, h, facecolor=color, edgecolor=edge, lw=lw)
        )

    def title(self, x, y, n, title):
        self.ax.add_patch(Circle((x + 5.7, y + self.offset), 5.7, facecolor=INK))
        self.text(x + 5.7, y, n, 8.5, WHITE, True, "center")
        self.text(x + 15, y, title, 10.1, INK, True)

    def dot(self, x, y, r, color=INK, edge=WHITE):
        self.ax.add_patch(
            Circle((x, y + self.offset), r, facecolor=color, edgecolor=edge, lw=0.5, zorder=2)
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
    p = Plate(323)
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
    for x, bg, label in [(2, LIGHT, "Stored context"), (105, BLUE, "New token"),
                         (200, RED, "Position marker"), (311, FOG, "Unfilled slot")]:
        p.box(x, 108, 9, 9, bg, GRID, .45)
        p.text(x + 13, 112.5, label, 9.1, INK, True)
    p.line(1, 123, 395, 123)
    p.offset = 14
    p.title(1, 121, 2, "Replace each marker with its token in all 24 layers")
    p.text(395, 121, "Outlined slot 149", 8.8, GRAY, False, "right")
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
    p.line(200, 188, 200, 250)
    p.title(1, 194, 3, "Fuse projection and attention")
    for x, w, lab, bg, fg in [
        (2, 46, "Project", LIGHT, INK),
        (65, 56, "Copy", ROSE, RED),
        (138, 53, "Attend", LIGHT, INK),
    ]:
        p.box(x, 205, w, 13, bg)
        p.text(x + w / 2, 211.5, lab, 8.7, fg, True, "center")
    p.arrow(50, 211, 63, 211)
    p.arrow(123, 211, 136, 211)
    p.box(2, 222, 189, 14, BLUE)
    p.text(96.5, 229, "Project and attend in one kernel", 8.7, WHITE, True, "center")
    p.title(210, 194, 4, "Split attention by visibility")
    for r in range(4):
        for c in range(7):
            x, y = 210 + 7.1 * c, 205 + 8 * r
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
    p.text(267, 210, "Tokens see known content.", 8.6, INK, True)
    p.text(267, 221, "Markers can also see other", 8.6)
    p.text(267, 232, "markers in their group.", 8.6)
    p.text(2, 245, "Only the marker keys and values expire.", 8.8, GRAY)
    p.text(210, 245, "Slashes mark pairs the kernel skips.", 8.8, GRAY)
    p.line(1, 254, 395, 254)
    p.title(1, 266, 5, "Reuse the same plan for new images")
    p.text(395, 266, "PyTorch attention on H20", 8.8, GRAY, False, "right")
    modes = data["execution"]["modes"]
    eager, prepared, replay = (modes[k]["ms"] for k in ("ordinary_normal", "prepared", "step_graph"))
    for j, (title, value) in enumerate([
        ("Eager execution", eager), ("Prepare the sampler", prepared), ("Replay all 20 steps", replay)
    ]):
        x = 1 + j * 136
        ink = WHITE if j == 2 else INK
        p.box(x, 276, 122, 32, [FOG, LIGHT, BLUE][j])
        p.text(x + 61, 284, title, 8.8, ink, True, "center")
        p.text(x + 61, 299, f"{value:.2f} ms", 11.1, ink, True, "center")
        if j:
            p.arrow(x - 13, 292, x - 2, 292)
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
    p = Plate(245)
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
    p.text(1, 238, "Start at 8, stop before 12.", 8.8, GRAY)
    p.line(138, 147, 138, 254)
    p.text(150, 152, "Time per image on H20 (ms)", 9.85, INK, True)
    p.text(395, 152, "Median", 8.8, GRAY, True, "right")
    trials = [r for r in rows("cache_requests.csv") if r["run"] == "source20"]

    def x_ms(ms):
        return 251 + (ms - 140) * 0.70

    for tick in (160, 200, 240):
        x = x_ms(tick)
        p.line(x, 161, x, 222, GRID, 0.55)
        p.text(x, 230, str(tick), 8.6, GRAY, False, "center")
    for j, (key, label, color) in enumerate([
        ("released", "Released LPD", GRAY),
        ("HH-indexed", "Reusable, indexed", MID),
        ("HH-masked", "Reusable, ranges", BLUE),
    ]):
        sample = sorted(float(r["request_ms"]) for r in trials if r["cell"] == key)
        y = 172 + j * 21
        p.text(150, y, label, 9.15, INK, j == 2)
        p.text(395, y, f"{np.median(sample):.2f} ms", 9.15, color if j == 2 else INK, True, "right")
        stacks = []
        for value in sample:
            x = x_ms(value)
            for dy in (0, -4.2, 4.2, -8.4, 8.4):
                if all((x - x0) ** 2 + (dy - dy0) ** 2 > 16 for x0, dy0 in stacks):
                    stacks.append((x, dy))
                    p.dot(x, y + dy, 2.23, color)
                    break
            else:
                raise ValueError("Request timings overlap")
    p.text(150, 230, "Seven runs per method", 8.65, GRAY)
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
    p = Plate(152)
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
    p.text(1, 75, "Blue marks the keys of tokens 0 and 1.", 9.2, BLUE, True)
    p.text(395, 75, "Pink indicates a copy between layouts.", 9.2, RED, True, "right")
    p.line(1, 84, 395, 84)
    p.title(1, 95, "b", "Cost of changing layout per image")
    p.text(395, 95, "Median and paired 95% interval", 8.8, GRAY, False, "right")
    p.text(2, 110, "Steps", 8.8, GRAY, True)
    p.text(53, 110, "Matched layouts faster", 8.8, GRAY, True)
    p.text(211, 110, "Time saved (ms)", 8.8, GRAY, True, "center")
    for j, tick in enumerate((0, 5, 10, 15)):
        x = 160 + 7 * tick
        p.line(x, 118, x, 150, GRAY if j == 0 else GRID)
    for i, key in enumerate(("source20", "confirm32")):
        entry = data["layout_cost"][key]
        y = 126 + 17 * i
        low, high = entry["interval"]
        ms = entry["penalty_ms"]
        p.text(14, y, str(entry["steps"]), 9.2, INK, True, "center")
        p.text(100, y, f"{entry['wins']} of {entry['blocks']} rounds", 9, INK, False, "center")
        p.line(160, y, 160 + 7 * ms, y, LIGHT, 6)
        p.line(160 + 7 * low, y, 160 + 7 * high, y, BLUE, 1.5)
        for x in (low, high):
            p.line(160 + 7 * x, y - 3, 160 + 7 * x, y + 3, BLUE, 0.85)
        p.dot(160 + 7 * ms, y, 3.6, BLUE)
        p.text(317, y, f"{ms:.2f} ms", 9.65, BLUE, True, "right")
        p.text(395, y, f"[{low:.2f}, {high:.2f}]", 9.2, GRAY, False, "right")
    return p


def visits(data):
    """Count visits to earlier rows under the two matched orders."""
    p = Plate(103)
    p.offset = -86
    p.text(1, 94, "Moving two patches earlier adds one visit to the cache", 10.3, INK, True)
    p.dot(6, 109, 3.35, WHITE, INK)
    p.text(15, 109, "Patch predicted now", 9.25, INK, True)
    p.box(123, 105.6, 12, 6.8, BLUE)
    p.text(140, 109, "Row already in cache", 9.25, BLUE, True)
    p.box(254, 105.6, 12, 6.8, RED)
    p.text(271, 109, "Extra row at step 4", 9.25, RED, True)
    for i, groups in enumerate(((1, 1, 2, 1), (1, 2, 1, 1))):
        x = 1 + i * 126
        p.text(x, 124, f"Pair at step {3 - i}", 9.35, INK, True)
        p.text(x, 138, "Step", 8.8, GRAY)
        p.line(x + 25, 160, x + 112, 160)
        for j, step in enumerate(steps(groups)):
            col = x + 36 + 21 * j
            p.text(col, 138, str(j + 1), 8.8, INK, True, "center")
            for k in range(step.queries):
                p.dot(col, 154 - k * 7.4, 3.1, WHITE, INK)
            for k in range(step.past):
                special = i == 1 and j == 3 and k == 3
                p.box(col - 6, 164 + 6 * k, 12, 5, RED if special else BLUE)
        total = counts(groups)
        p.text(x, 169, str(total["visits"]), 10, BLUE, True)
        p.text(x, 181, "visits", 8.55, BLUE)
        p.text(x + 71, 124, f'{total["allowed"]} pairs', 8.6, GRAY)
    p.line(245, 117, 245, 187)
    a, b = data["schedules"]["reuse"]["arms"]
    p.text(255, 124, "Full 20-step schedules", 9.45, INK, True)
    p.text(255, 141, f"{a['visits']:,} to {b['visits']:,} visits", 11.2, BLUE, True)
    p.text(255, 155, f"{b['visits'] / a['visits'] - 1:.0%} more chances for reuse", 9.3, BLUE, True)
    p.text(255, 171, f"{a['allowed']:,} attention pairs", 9, GRAY)
    p.text(255, 183, "in either schedule", 9, GRAY)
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
    """Separate the time saved at a fixed schedule from the effect of extra steps."""
    p = Plate(133)
    trials = [r for r in data["sweep"] if r["cfg"] == 4.8]
    p.title(1, 7, "a", "Time per image on H20 (ms)")
    p.title(214, 7, "b", "Change in FID with more steps")
    p.line(207.5, 1, 207.5, 132)
    for x, col, label, marker in [(11, GRAY, "Released LPD", "s"), (115, BLUE, "Our cache", "o")]:
        p.ax.plot(x, 22, ls="none", marker=marker, ms=5.6, mfc=col, mec=WHITE, mew=0.3)
        p.text(x + 6, 22, label, 9.1, col, True)
    p.text(214, 22, "Negative values favor the longer schedule.", 8.7, GRAY)
    x = lambda n: 23 + (n - 16) * 10.2
    y = lambda ms: 100 - (ms - 120) * .285
    limit = trials[1]["released"]
    p.box(5, y(limit), 197, y(102) - y(limit), FOG)
    p.line(5, y(limit), 202, y(limit), RED, .70, (0, (3, 2)))
    p.text(201, y(limit) + 14, f"Budget {limit:.0f} ms", 8.3, RED, True, "right")
    for r in trials:
        p.text(x(r["steps"]), 113, str(r["steps"]), 8.75, GRAY, True, "center")
    p.text(101, 127, "Prediction steps", 9.1, INK, True, "center")
    for j, (key, color, marker) in enumerate((("released", GRAY, "s"), ("range_ms", BLUE, "o"))):
        points = [(x(r["steps"]), y(r[key])) for r in trials]
        p.ax.plot(*zip(*points), color=color, marker=marker, ms=5.7, mec=WHITE, mew=.55, lw=1.35, zorder=2)
        offsets = [[(-1, -7.9), (-2, -9), (-2, -9), (0, -8)], [(0, 0), (1, 9), (5, 9), (0, -9)]]
        for i, ((px, py), r) in enumerate(zip(points, trials)):
            dx, dy = offsets[j][i]
            if i == 0 and j == 1:
                dx, dy = 0, -7.1
            p.text(px + dx, py + dy, f"{r[key]:.1f}", 8.7, color, True, "center", bbox={"facecolor": "white" if py+dy < y(limit) else FOG, "edgecolor": "none", "pad": .25})
    scale = lambda delta: 55 - 169 * delta
    for delta in (.1, 0, -.1, -.2):
        py = scale(delta)
        p.line(239, py, 395, py, INK if not delta else GRID, .85 if not delta else .45)
        label = f"{delta:+.1f}".replace("-", "−") if delta else "0"
        p.text(235, py, label, 8.5, GRAY, False, "right")
    for i, change in enumerate(data["step_contrasts"]):
        px = 263 + 54 * i
        low, high = change["delta_fid_ci"]
        delta = change["delta_fid"]
        color = BLUE if high < 0 else GRAY
        p.line(px, scale(low), px, scale(high), color, 1.6)
        for bound in (low, high):
            p.line(px - 5, scale(bound), px + 5, scale(bound), color, 1)
        p.dot(px, scale(delta), 3.5, color)
        p.text(px, scale(high) - 7.5, f"{delta:+.3f}".replace("-", "−"), 8.8, color, True, "center", bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.12})
        p.text(px, 113, f"{change['before']} → {change['after']}", 8.65, INK, True, "center")
    p.text(316, 127, "Paired 95% intervals", 9.1, INK, True, "center")
    return p


def batch(data):
    """Compare fusion with direct reading and show the wait for the entire batch."""
    p = Plate(159)
    p.title(1, 7, "a", "When does fusion help?")
    p.title(168, 7, "b", "How long does a batch take?")
    p.line(160, 1, 160, 158)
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

    p.text(1, 23, "Time saved vs. direct reading (%)", 8.9, GRAY)
    zero = 84
    p.line(2, zero, 157, zero, GRAY, 0.8)
    for j, batch_size in enumerate(sorted({int(r["batch"]) for r in sample})):
        direct = times("query_buffer_triton", batch_size)
        fused = times("fused_query", batch_size)
        if direct.keys() != fused.keys():
            raise ValueError("Missing paired timing round")
        saving = 100 * (1 - np.median(list(fused.values())) / np.median(list(direct.values())))
        h = saving * 2
        x = 10.5 + 22.6 * j
        c = BLUE if saving > 0 else RED
        p.box(x - 6.8, zero - max(h, 0), 13.6, abs(h), c)
        p.text(
            x,
            zero - h - (6.6 if h > 0 else -6.6),
            f"{saving:.1f}".replace("-", "−"),
            8.1,
            c,
            True,
            "center",
        )
        p.text(x, 139, str(batch_size), 8.6, GRAY, False, "center")
    p.text(79, 153, "Images per batch", 9, INK, True, "center")
    p.text(168, 23, "Images per second", 8.8, GRAY)
    for j, (_, name, c, marker) in enumerate(names):
        a = [255, 307, 355][j]
        symbol(a, 23, marker, c, 5.6)
        p.text(a + 6, 23, name, 8.65, INK)

    def coord(wait, rate):
        return 184 + (wait - 265) * 0.308, 128 - (rate - 45) * 2.26

    for rate in (50, 60, 70, 80):
        x, y = coord(265, rate)
        p.text(179, y, str(rate), 8.5, GRAY, False, "right")
        p.line(x, y, 274 if rate == 50 else 393, y, GRID, 0.5)
    for time in (300, 450, 600, 750, 900):
        p.text(coord(time, 45)[0], 139, str(time), 8.6, GRAY, False, "center")
    p.text(289, 153, "Time to return the batch (ms)", 9, INK, True, "center")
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
    p.title(245, 7, "b", "The same three kernels")
    p.line(238, 1, 238, 146)
    methods = [
        ("PyTorch", None),
        ("Fixed tiles", "fixed_tiles"),
        ("Tuned", "autotuned_tiles"),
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
    p.text(245, 22, "First difference and token match", 8.8, GRAY)
    groups = [(207, "Dog"), (360, "Otter"), (388, "Panda")]
    for j, label in enumerate(["Fixed", "Tuned", "2 kern."]):
        p.text(298 + j * 39, 36, label, 8.7, GRAY, True, "center")
    for i, (cls, label) in enumerate(groups):
        y = 44 + 27.5 * i
        p.text(245, y+12.5, label, 8.55, INK, True)
        for j, (_, key) in enumerate(methods[1:]):
            (r,) = [x for x in obs if x["reader"] == key and int(x["class"]) == cls]
            pct = int(r["matching_final_tokens_percent"])
            x = 279 + 39 * j
            bg,ink = (ROSE,RED) if pct <= 55 else (BLUE,WHITE) if pct >= 85 else (LIGHT,INK) if pct >= 75 else (FOG,INK)
            p.box(x,y,37.8,26,bg)
            p.text(x+19,y+7.2, f"Step {r['first_different_step']}",8.25, ink, False, "center")
            p.text(x+19,y+19.5, f"{pct}%",9.75,ink,True,"center")
    p.text(245,134,"All three diverge at step 8",8.8,BLUE,True)
    p.text(245,144,"on the otter, with 69–71% agreement.",8.5,INK)
    return p


def retained(data):
    """Follow a stored key through reuse and compare two ways of computing it."""
    p = Plate(111)
    (k,) = table("randar_saved_key")
    q = document("randar_quality")
    p.title(1, 7, "a", "A rounding difference persists")
    p.text(1,21, "A100   /   layer 0   /   batch 16",8.75, GRAY)
    for x, label in [(83, f"Step {k['write_step']}"), (154, f"Step {k['read_step']}")]:
        p.text(x,35,label,8.65,INK,True,"center")
    for i, (label, key, bg, ink) in enumerate([
        ("Released","released_key",LIGHT,BLUE),("Fused","fused_key",ROSE,RED)
    ]):
        y = 49 + i * 17
        p.text(1,y,label,8.75,INK,True)
        for x in [83,154]:
            p.tile(x-18,y-7.5,36,15,k[key],bg,ink,True,10.1)
        p.arrow(103,y,134,y,ink)
    p.text(1, 84, "Replace the 22 earlier keys at step 12",8.7,INK,True)
    p.text(1, 100, "Error",8.75,GRAY,True)
    p.text(29,100,f"{float(k['rmse_fused_keys']):.6f}",8.95,RED,True)
    p.arrow(69,100,83,100)
    p.text(87,100,f"{float(k['rmse_released_keys']):.8f}",8.95,BLUE,True)
    p.text(180,100,f"÷ {data['key_error']['factor']:.0f}",10.1,BLUE,True,"right")
    p.line(188,1,188,110)
    p.title(195, 7, "b", "What does preserving the keys cost?")
    p.text(195,21,"H20   /   batch 24   /   time per decoded image",8.6,GRAY)
    p.text(195,35,"Fusion",8.7,INK,True)
    for x,label in [(270,"Full"),(325,"Selective"),(379,"Change")]:
        p.text(x,35,label,8.6,INK,True,"center")
    ms = data["randar"]["24"]["ms"]
    scores = q["24"]["replay"]
    for i,(label, a, b, spec) in enumerate([
        ("Cache error",scores["fused"]["cache_mean_err"],scores["selective_fused"]["cache_mean_err"],".4f"),
        ("Score error",scores["fused"]["logit_mean_err"],scores["selective_fused"]["logit_mean_err"],".4f"),
        ("Time (ms)",ms["fused"],ms["selective_fused"],".2f"),
    ]):
        y = 49+i*17
        p.text(195,y,label,8.7,INK,True)
        for x,v in [(270,a),(325,b)]:
            p.text(x,y,format(v,spec) if v else "0",9,INK,False,"center")
        p.tile(360,y-7,35,14,f"{(b/a-1)*100:+.0f}%".replace("-","−"), LIGHT if b<a else ROSE, BLUE if b<a else RED,True,8.8)
    p.line(195,41,395,41)
    p.text(195,101,"All 506 stored rows match with selective fusion.",8.44,BLUE,True)
    return p



def edits(data):
    """Recover what each optimization contributes and compare at equal elapsed time."""
    p = Plate(119)
    p.title(1,7,"a","Two edits in all three winners")
    p.text(1,23,"Combine adjacent writes",8.95,INK,True)
    p.text(1,37,"Step 15",8.65,GRAY)
    p.tile(42,30,63,14,"18 tokens",LIGHT,INK,True,8.6)
    p.tile(107,30,68,14,"18 markers",ROSE,RED,True,8.6)
    p.tile(42,46,133,14,"One write for 36 rows",BLUE,WHITE,True,8.8)
    p.text(1,76,"Keep group sizes on the CPU",8.95,INK,True)
    p.text(1,89,"Waits for a GPU value per image on L40S",8.6,GRAY)
    p.text(1,107,"Before",8.9,INK,True)
    p.text(43,107,"259",11.7,RED,True)
    p.arrow(68,107,109,107)
    p.text(118,107,"After",8.9,INK,True)
    p.text(150,107,"1",11.7,BLUE,True)
    p.line(184,15,184,117)
    p.title(191,7,"b","Time saved by each edit")
    p.text(191,22,"Milliseconds per decoded image",8.7,GRAY)
    for x,name in [(192,"Schedule"),(282,"Separate writes"),(357,"One write")]:
        p.text(x,36,name,8.65,INK,True,"left" if x==192 else "center")
    h20={r["edit"]:r for r in table("h20_edit_ablations")}
    l40=table("l40s_ablation")
    for i,(gpu,name,edit,field) in enumerate([
        ("H20","GPU", "cache write","write_ms"),
        ("H20","CPU","both","both_ms"),
        ("L40S","GPU","cache write","write_ms"),
        ("L40S","CPU","both","both_ms"),
    ]):
        y = 51 + i*17 + (4 if i>1 else 0)
        if i in (0,2):
            p.line(191,y-9.5,395,y-9.5)
            p.text(191,y+8.5,gpu,8.4,INK,True)
        p.text(221,y,name,8.6,GRAY,False)
        for j in range(2):
            desc="Reference"
            if j or i%2:
                key = edit if j else "CPU scheduling"
                col = field if j else "scheduling_ms"
                if gpu=="H20":
                    a,b=[float(h20[key][f"{v}_ms_saved"]) for v in ("min","max")]
                else:
                    a,b=min(float(r[col]) for r in l40),max(float(r[col]) for r in l40)
                desc=f"{a:.2f}–{b:.2f}"
            ink,fill = [(GRAY,FOG),(INK,LIGHT),(WHITE,BLUE)][j+i%2]
            p.tile(246+75*j,y-7.7,73.5,15.4,desc,fill,ink,True,8.9)
    return p


def feedback(data):
    """Show how validation changed which proposals survived each round."""
    p=Plate(87)
    p.line(0,.5,396,.5)
    p.title(1,11,"c","Which proposals passed?")
    p.text(395,11,"Rounds 2 and 3 by model   /   blue passes",8.6,GRAY,False,"right")
    for x, name in [(1,"Feedback"),(112,"Round 1"),(175,"Round 2"),(232,"Round 3"),(299,"Astra"),(361,"Sol")]:
        p.text(x,27,name,8.6,GRAY,True,"left" if x==1 else "center")
    p.line(1,33,395,33)
    p.line(143,19,143,86)
    p.line(267,19,267,86)
    for i,(mode,name) in enumerate([("blind","None"),("correctness","Checks only"),("feedback","Checks and times")]):
        y=42+i*17.7
        p.text(1,y,name,8.6,INK,True)
        runs=[[data["refinement"]["rounds"][mode][model][k] for k in range(5)] for model in ["astra","sol"]]
        for a,x in enumerate([112,175,232]):
            obs=[v for model in runs for calls in model for v in calls[a]]
            fill,ink=(FOG,GRAY) if a==0 else ((ROSE,RED) if sum(obs)<15 else (LIGHT,INK) if not all(obs) else (BLUE,WHITE))
            p.tile(x-27,y-8,54,16,f"{sum(obs)}/{len(obs)}",fill,ink,a>0,9.3)
        for j, model in enumerate(runs):
            obs=[v for calls in model for v in calls[1]+calls[2]]
            x=276+j*62
            for idx,ok in enumerate(obs):
                xx,yy=x+4.65*(idx%10),y-5+(idx//10)*5.4
                p.box(xx,yy,4.05,4.7,BLUE if ok else ROSE)
                if not ok:p.line(xx+.5,yy+4,xx+3.55,yy+.5,RED,.8)
    return p


def transfer(data):
    """Measure the effect of fusing projection at matched model and batch size."""
    p = Plate(121)
    trials = table("reader_transfer_batch16") + rows("reader_transfer_batch24.csv")
    times = {
        (r["generator"], r["gpu"], int(r["batch"])): (float(r["direct_ms"]), float(r["fused_ms"]))
        for r in trials
    }
    for size, t in data["randar"].items():
        times["RandAR", "H20", int(size)] = (t["ms"]["direct"], t["ms"]["fused"])
    p.text(1, 6, "Time saved by fusion over direct reading", 10.2, INK, True)
    p.text(395, 6, "Blue saves time. Red adds time.", 9.3, INK, False, "right")
    zero, scale = 67, 1.03
    for v in (0, 20, 40):
        y = zero - v * scale
        p.text(26, y, f"{v}%", 8.5, GRAY, False, "right")
        p.line(30, y, 395, y, GRID if v else INK, .5 if v else .9)
    p.line(213, 17, 213, 113)
    for i, (model, gpu) in enumerate([
        ("LPD", "H20"), ("LPD", "A100 PCIe"), ("RandAR", "H20"), ("RandAR", "A100 SXM4")
    ]):
        x = 76 + 91 * i
        for j, size in enumerate([16, 24]):
            direct, fused = times[model, gpu, size]
            saving = 100 * (1 - fused / direct)
            mid = x + (j - .5) * 38
            fill = RED if saving < 0 else (MID if j == 0 else BLUE)
            p.box(mid - 14, zero, 28, -saving * scale, fill)
            label = f"{saving:+.1f}%".replace("-", "−")
            p.text(mid, zero - saving * scale + (-6 if saving > 0 else 6), label,
                   8.9, RED if saving < 0 else INK, True, "center")
            p.text(mid, 90, str(size), 8.8, GRAY, True, "center")
        p.text(x, 101, gpu, 8.6, INK, False, "center")
        if i % 2 == 0:
            p.tile(x - 45, 107, 180, 13, model, FOG, INK, True, 8.95)
    p.text(1, 90, "Batch", 8.7, GRAY, True)
    return p


def tile_boundary(data):
    """Show where the marker projection stops fitting the attention tile."""
    rows = {(r["batch"], r["total_rows"]): r for r in data["tiles"]}
    p = Plate(89)
    p.line(0, 0.6, 396, 0.6)
    p.title(0.5, 10, "c", "Projecting 20 markers")
    for x, label, bg in [(1,"Context",LIGHT),(47,"Marker",RED),(87,"Pad",FOG)]:
        p.box(x, 19.5, 7, 7, bg, GRID, .3)
        p.text(x + 9.5, 23, label, 8.3, GRAY)
    for y, label, n in [(38, "32 rows", 32), (54, "33 rows", 33), (74, "Compact", None)]:
        r = rows[24, n or 33]
        version = "current" if n else "compact"
        width = r["resources"][version]["projection_tile_rows"]
        start = (n or r["queries"]) - r["queries"]
        p.text(1, y, label, 8.65, INK, True)
        x, scale = 41, 1.15
        p.box(x, y - 5.4, width * scale, 10.8, FOG, GRID)
        if start:
            p.box(x, y - 5.4, start * scale, 10.8, LIGHT)
        p.box(x + start * scale, y - 5.4, r["queries"] * scale, 10.8, RED)
        for j in range(4, width, 4):
            p.line(x + j * scale, y - 5.4, x + j * scale, y + 5.4, WHITE, 0.42)
        p.text(x + width * scale + 3, y, str(width), 8.65, INK, True)
    p.line(1, 63, 127, 63)
    p.line(133, 6, 133, 87)
    p.title(139, 10, "d", "Layer time saved (%)")
    for j, label in enumerate(["Rows", "B16", "B24", "B32"]):
        p.text([150, 180, 214, 248][j], 23, label, 8.5, GRAY, True, "center")
    for i, n in enumerate([31, 32, 33, 40]):
        y = 35 + 14 * i + (3 if i > 1 else 0)
        p.text(150, y, str(n), 9, INK, True, "center")
        for j, b in enumerate([16, 24, 32]):
            v = rows[b, n]["paired_saving_pct"]
            label = f"{v:+.1f}".replace("-", "−") if abs(v) >= .05 else "0.0"
            fill = FOG if abs(v) < 1 else (BLUE if v > 12 else LIGHT) if v > 0 else ROSE
            fg = WHITE if fill == BLUE else RED if v < -1 else INK
            p.tile(163.7 + j * 34, y - 6.6, 32.6, 13.2, label, fill, fg, True, 9)
    p.line(139, 57.5, 264, 57.5, INK, .8)
    p.line(270, 6, 270, 87)
    p.title(276, 10, "e", "33 rows, batch 24")
    p.text(276, 23, "Tile rows", 8.25, GRAY, True)
    p.text(352, 23, "Full", 8.25, GRAY, True, "right")
    p.text(395, 23, "Compact", 8.25, GRAY, True, "right")
    r = rows[24, 33]
    for i, (label, key) in enumerate([
        ("Projection", "projection_tile_rows"),
        ("Attention", "attention_tile_rows"),
        ("Reg./thread", "registers_per_thread"),
        ("Shared KiB", "shared_memory_bytes"),
        ("Tensor instr.", "tensor_pipe_instructions"),
    ]):
        y = 35 + i * 11.4
        p.text(276, y, label, 8.45)
        for kind, x in [("current", 352), ("compact", 395)]:
            if key == "tensor_pipe_instructions":
                value = f"{r['fused_kernel_ncu'][kind][key] / 1e6:.2f}M"
            else:
                v = r["resources"][kind][key]
                value = str(v // 1024 if key == "shared_memory_bytes" else v)
            color = INK if kind == "current" or i == 1 else BLUE if i == 0 else RED
            p.text(x, y, value, 8.65, color, kind == "compact", "right")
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
        details = args.out / "panels"
        details.mkdir(exist_ok=True)
        tile_boundary(data).save(details, "tile_boundary", args.formats)
        visits(data).save(details, "cache_visits", args.formats)
        feedback(data).save(details, "feedback", args.formats)


if __name__ == "__main__":
    main()
