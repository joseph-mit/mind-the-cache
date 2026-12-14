"""Draw the README illustrations from the same records as the print figures."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from mind_the_cache.cache.schedule import steps
from mind_the_cache.results.data import rows
from mind_the_cache.results.figures import photographs
from mind_the_cache.results.studies import activity, context, document, table

INK, GRAY, BLUE, SKY = "#1d1d1f", "#4d5f77", "#103f9e", "#3075dc"
RED, ROSE, FOG, LINE = "#bb3035", "#fde6e4", "#f5f8fd", "#cfdae9"
ICE, WHITE = "#d6e6ff", "#ffffff"
SANS = "Arial, Liberation Sans, sans-serif"
SERIF = "Georgia, Times New Roman, Liberation Serif, serif"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("xlink", XLINK)


def element(parent, tag, **attrs):
    values = {k.replace("_", "-"): f"{v:g}" if isinstance(v, float) else str(v) for k, v in attrs.items()}
    return ET.SubElement(parent, tag, values)


class Graphic:
    """Use one coordinate system for text, geometry and the accessible description."""

    def __init__(self, h, title, description, w=1280):
        self.svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", role="img",
                              viewBox=f"0 0 {w} {h}", width=str(w), height=str(h))
        element(self.svg, "title").text = title
        element(self.svg, "desc").text = description
        self.defs = element(self.svg, "defs")
        g = element(self.defs, "linearGradient", id="ocean", x2="0%", y2="100%")
        for at, color in [(0, "#103783"), (60, "#185ac1"), (100, "#5296ff")]:
            element(g, "stop", offset=f"{at}%", stop_color=color)

    def text(self, x, y, label, size=25, color=INK, anchor="middle", bold=False, serif=False, space=0):
        node = element(self.svg, "text", x=x, y=y, fill=color, font_size=size, text_anchor=anchor,
                       font_weight=600 if bold else 400, font_family=SERIF if serif else SANS,
                       letter_spacing=space)
        node.text = str(label)
        return node

    def rect(self, x, y, width, height, color, radius=0, **attrs):
        return element(self.svg, "rect", x=x, y=y, width=width, height=height,
                       rx=radius, fill=color, **attrs)

    def line(self, x1, y1, x2, y2, color=LINE, width=2):
        element(self.svg, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width)

    def header(self, topic, title, subtitle):
        self.rect(0, 0, 1280, int(self.svg.get("height")), WHITE)
        self.text(640, 57, topic.upper(), 19, GRAY, space=4)
        self.text(640, 134, title, 61, serif=True, space=-1)
        self.text(640, 188, subtitle, 27, GRAY)

    def save(self, path):
        ET.indent(self.svg)
        ET.ElementTree(self.svg).write(path, encoding="utf-8", xml_declaration=True)


def entrance(item, delay):
    """A brief reveal leaves the complete diagram visible in static viewers."""
    element(item, "animate", attributeName="opacity", values="0.25;1", dur="0.45s",
            begin=f"{delay:.2f}s", fill="freeze")


def navigation(gpu):
    title = "Run experiments" if gpu else "Rebuild results"
    note = "Measure on a GPU" if gpu else "Reproduce on a CPU"
    p = Graphic(122, title, note, w=596)
    ink, steel, edge = "#102540", "#3d5672", "#b5c3d2"
    p.rect(1, 1, 594, 120, WHITE, 11, stroke=edge, stroke_width=2)
    if gpu:
        p.line(27, 26, 27, 98, ink, 3)
        p.line(20, 27, 27, 27, ink, 3)
        p.rect(31, 32, 99, 54, ink, 5)
        p.line(51, 91, 93, 91, steel, 4)
        p.line(97, 91, 111, 91, steel, 4)
        for x in (57, 104):
            element(p.svg, "circle", cx=x, cy=59, r=20, fill=WHITE)
            for angle in range(0, 360, 45):
                element(p.svg, "path", d=f"M{x} 59 q-12 -9 -2 -18 q7 3 2 18",
                        fill=ink, transform=f"rotate({angle} {x} 59)")
            element(p.svg, "circle", cx=x, cy=59, r=5, fill=BLUE, stroke=WHITE, stroke_width=1.5)
    else:
        for t in range(-24, 25, 8):
            p.line(76 + t, 19, 76 + t, 103, steel, 2.5)
            p.line(34, 61 + t, 118, 61 + t, steel, 2.5)
        p.rect(43, 28, 66, 66, ink, 6)
        p.rect(51, 36, 50, 50, WHITE, 4)
        for y in (41, 62):
            for x in (56, 77):
                p.rect(x, y, 19, 19, BLUE if x == 77 and y == 41 else ink, 1.5)
    p.text(153, 57, title, 34, ink, "start", bold=True, space=-0.8)
    p.text(154, 91, note, 24, steel, "start")
    element(p.svg, "path", d="M524 61h34m-12-12 12 12-12 12", stroke=BLUE, stroke_width=3.5,
            stroke_linecap="round", stroke_linejoin="round", fill="none")
    return p


def overview(data):
    order = document("illustration")
    plan = steps(order["group_sizes"])
    rank = 1 + np.argsort(order["spatial_order"]).reshape(16, 16)
    slot = plan[14].live + 8
    p = Graphic(738, "One patch across two steps", "A marker is replaced by a sampled token at the same address.")
    p.header("The cache", "One slot, two jobs.", "Follow the outlined patch from a position to a prediction.")
    for i, x in enumerate([124, 804]):
        s = plan[14 + i]
        color = RED if i == 0 else BLUE
        p.text(x + 176, 260, f"Step {15 + i}", 28, INK, bold=True)
        for r, c in np.ndindex(rank.shape):
            pos = rank[r, c]
            fill = FOG if pos >= s.end else RED if pos >= s.live else BLUE if pos >= s.past else ICE
            p.rect(x + 22 * c, 284 + 22 * r, 20, 20, fill, 3)
        r, c = np.argwhere(rank == slot)[0]
        p.rect(x + c * 22 - 4, 280 + r * 22, 28, 28, "none", 4, stroke=INK, stroke_width=3)
        txt = "Where to draw" if not i else "What was drawn"
        p.text(x + 176, 684, txt, 30, color, bold=True)
    p.text(640, 371, f"Slot {slot}", 35, INK, bold=True)
    p.text(640, 415, "Sample a token", 24, GRAY)
    p.rect(525, 448, 40, 40, RED, 7)
    element(p.svg, "path", d="M584 468h106m-14-14 14 14-14 14", fill="none", stroke=GRAY, stroke_width=3)
    entrance(p.rect(715, 448, 40, 40, BLUE, 7), .4)
    p.text(545, 525, "Marker", 23, RED)
    p.text(735, 525, "Token", 23, BLUE)
    p.text(640, 582, "Light blue = stored", 22, GRAY)
    p.text(640, 615, "Gray = unused", 22, GRAY)
    return p


def replay(data):
    p = Graphic(633, "Activity during one image", "Three traces per mode. Darker intervals contain more GPU work.")
    p.header("Sampler replay", "Replay keeps the GPU busy.", "Each strip follows one request. Dark blue means the GPU is busy.")
    left, scale = 236, 2.94
    modes = ("prepared", "step_graph", "whole_graph")
    for t in range(0, 201, 50):
        x = left + t * scale
        p.line(x, 266, x, 528)
        p.text(x, 248, f"{t} ms", 22, GRAY)
    p.text(1029, 248, "Gaps > 10 µs", 22, GRAY)
    p.text(1180, 248, "Active", 22, GRAY)
    for i, name in enumerate(("Prepared", "Step replay", "One graph")):
        y = 321 + 89 * i
        r = data["profiles"][modes[i]]
        p.text(44, y, name, 27, INK, "start", bold=True)
        p.text(1029, y, f"{r['gaps_10us']:,.0f}", 35, RED if not i else BLUE)
        p.text(1180, y, f"{r['busy_pct']:.1f}%", 32, BLUE)
    for mode, r, start, end in activity():
        if mode not in modes:
            continue
        # Integrate the recorded union of kernel and memory events in one-millisecond bins.
        edges = np.minimum(np.arange(0, r["window_ms"] + 1), r["window_ms"]) * 1e6
        k = np.searchsorted(end, edges)
        total = np.r_[0, (end - start).cumsum()][k] + np.maximum(0, edges - np.r_[start, np.inf][k])
        fractions = np.clip(np.diff(total) / np.diff(edges), 0, 1)
        y = 282 + modes.index(mode) * 89 + r["trace"] * 20
        for i, value in enumerate(fractions):
            color = "#" + "".join(f"{round(a + (b - a) * value):02x}" for a, b in
                                   zip((239, 245, 255), (12, 66, 165)))
            width = (edges[i + 1] - edges[i]) / 1e6 * scale
            p.rect(left + i * scale, y, width + .25, 17, color)
    p.line(44, 550, 1236, 550)
    p.text(640, 594, "Medians of three H20 traces per mode. Latency is measured separately with tracing off.", 23, GRAY)
    return p


def regroup(data):
    pair = data["schedules"]["reuse"]
    before, after = [context(a["groups"]) for a in pair["arms"]]
    focus = int(np.argmax(after - before))
    rank = np.argsort(document("illustration")["spatial_order"]).reshape(16, 16)
    buf = BytesIO()
    Image.fromarray(photographs()[:, -384:]).save(buf, format="PNG")
    p = Graphic(786, "How context changes", "Blue outlines enclose extra information available to the red patch.")
    p.header("Prediction order", "What can this patch see?", "The order stays fixed. Only the boundaries between groups move.")
    photo = element(p.defs, "image", id="tiger", width=384, height=384)
    photo.set(f"{{{XLINK}}}href", "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    for i, (n, label) in enumerate([(before[focus], "Small groups first"), (after[focus], "Large groups first")]):
        x = 140 + i * 616
        p.text(x + 192, 258, label, 29, INK, bold=True)
        element(p.svg, "use", x=x, y=286).set(f"{{{XLINK}}}href", "#tiger")
        for r, c in np.ndindex(rank.shape):
            pos = rank[r, c]
            u, v = x + c * 24, 286 + r * 24
            if pos == focus:
                p.rect(u - 1, v - 1, 26, 26, RED, stroke=WHITE, stroke_width=3)
            elif pos >= n:
                p.rect(u, v, 24.25, 24.25, "#e4ebf4", stroke=WHITE, stroke_width=.65)
            elif pos >= before[focus]:
                p.rect(u, v, 24, 24, "none", stroke=WHITE, stroke_width=4)
                entrance(p.rect(u, v, 24, 24, "none", stroke=SKY, stroke_width=3), .3)
        p.text(x + 192, 724, f"{n} visible patches", 31, BLUE, bold=True)
    p.text(640, 468, f"+{after[focus] - before[focus]}", 68, BLUE, serif=True)
    p.text(640, 509, "earlier patches", 24, GRAY)
    return p


def batches(data):
    obs = rows("reader_sweep.csv")

    def timing(n, mode):
        return median(float(r["ms_per_image"]) for r in obs if int(r["batch"]) == n and r["implementation"] == mode)

    p = Graphic(665, "Where the custom readers switch places", "Time saved by fusion, relative to direct reading on H20.")
    p.header("Batch size", "Where does fusion lose its lead?", "At 24 images, fusion first takes longer than direct reading on H20.")
    zero = 408
    p.text(48, 259, "Fusion", 24, BLUE, "start", True)
    p.text(48, 290, "faster", 24, BLUE, "start")
    p.text(48, 480, "Direct", 24, RED, "start", True)
    p.text(48, 511, "faster", 24, RED, "start")
    for i, n in enumerate((1, 16, 24, 32, 40, 48, 64)):
        v = 100 * (1 - timing(n, "fused_query") / timing(n, "query_buffer_triton"))
        mid = 224 + i * 156
        height = abs(v) * 7
        y = zero - height if v > 0 else zero
        if n in (16, 24):
            p.rect(mid - 70, 230, 140, 358, FOG, 16)
        fill = "url(#ocean)" if v > 0 else RED
        entrance(p.rect(mid - 39, y, 78, height, fill, 4), .1 * i)
        p.text(mid, zero - v * 7 + (-13 if v > 0 else 34), f"{v:+.1f}%".replace("-", "−"),
               29, RED if v < 0 else BLUE, bold=True)
        p.text(mid, 627, n, 29, INK, bold=n in (16, 24))
    p.line(170, zero, 1236, zero, GRAY)
    p.text(48, 416, "0%", 23, GRAY, "start")
    p.text(48, 627, "Images", 25, GRAY, "start")
    return p


def boundary(data):
    obs = {r["total_rows"]: r for r in data["tiles"] if r["batch"] == 24}
    p = Graphic(641, "One row changes the work", "The attention tile doubles at 33 active rows.")
    p.header("Inside one layer", "A single row reverses the gain.",
             "Each square is one row of the attention tile. The number of markers stays at 20.")
    for i, (label, fill) in enumerate([("Context", ICE), ("Marker", BLUE), ("Padding", FOG)]):
        x = 364 + i * 210
        p.rect(x, 227, 24, 24, fill, 5, stroke=LINE)
        p.text(x + 36, 247, label, 24, GRAY, "start")
    for i, n in enumerate((32, 33)):
        r = obs[n]
        mid = 338 + 604 * i
        p.text(mid, 317, f"{n - r['queries']} context + {r['queries']} markers", 29, INK, bold=True)
        capacity = r["resources"]["current"]["attention_tile_rows"]
        for j in range(capacity):
            y = 353 + 29 * (j // 16)
            color = ICE if j < n - r["queries"] else BLUE if j < n else FOG
            cell = p.rect(mid - 231 + 29 * (j % 16), y, 26, 26, color, 5, stroke=LINE)
            if j >= 32:
                entrance(cell, .45)
        p.text(mid, 513, f"{n} active rows in a {capacity}-row tile", 25, GRAY)
        saving = r["paired_saving_pct"]
        cost = "saves" if saving > 0 else "costs"
        p.text(mid, 583, f"Packing {cost} {abs(saving):.1f}%", 43, BLUE if saving > 0 else RED, serif=True)
    p.line(640, 290, 640, 601)
    return p


def transfer(data):
    inputs = table("reader_transfer_batch16") + rows("reader_transfer_batch24.csv")
    times = {(r["generator"], r["gpu"], int(r["batch"])): (float(r["direct_ms"]), float(r["fused_ms"]))
             for r in inputs}
    for n, item in data["randar"].items():
        times["RandAR", "H20", int(n)] = item["ms"]["direct"], item["ms"]["fused"]
    p = Graphic(612, "Fusion across models and GPUs", "Change in time when the fused reader replaces the direct reader.")
    p.header("Transfer", "Same batch, different decision.",
             "At 24 images, changing either the model or the GPU makes fusion faster.")
    for x, label in [(76, "Generator"), (315, "GPU"), (692, "16 images"), (1024, "24 images")]:
        p.text(x, 259, label, 24, GRAY, "start" if x < 600 else "middle")
    for i, (model, gpu) in enumerate([("LPD", "H20"), ("LPD", "A100 PCIe"), ("RandAR", "H20"), ("RandAR", "A100 SXM4")]):
        y = 313 + i * 72
        p.text(76, y + 9, model, 27, INK, "start", True)
        p.text(315, y + 9, gpu, 26, INK, "start")
        for j, n in enumerate((16, 24)):
            direct, fused = times[model, gpu, n]
            v = 100 * (1 - fused / direct)
            x = 692 + 332 * j
            bg, ink = (ROSE, RED) if v < 0 else ((BLUE, WHITE) if v >= 30 else (ICE, BLUE))
            p.rect(x - 162, y - 32, 324, 64, bg, 10)
            p.text(x, y + 10, f"{abs(v):.1f}% {'slower' if v < 0 else 'faster'}", 27, ink, bold=True)
    return p


def feedback(data):
    study = data["refinement"]
    p = Graphic(641, "Which proposals passed?", "Each square represents one proposed edit after the first round.")
    p.header("Program search", "Which edits pass the checks?",
             "Each square is an edit in round 2 or 3. Blue passed the checks. A red slash marks a failure.")
    for x, label in [(48, "Feedback"), (512, "GPT-6 Astra"), (864, "GPT-6.1 Sol"), (1142, "Passed")]:
        p.text(x, 262, label, 25, GRAY, "start" if x == 48 else "middle")
    for i, (mode, label) in enumerate([("blind", "None"), ("correctness", "Validation"),
                                      ("feedback", "Validation and time")]):
        y = 324 + 100 * i
        p.text(48, y + 10, label, 26, INK, "start", True)
        for j, model in enumerate(("astra", "sol")):
            for k, trial in enumerate(study["rounds"][mode][model]):
                for m, round_edits in enumerate(trial[1:]):
                    for h, passed in enumerate(round_edits):
                        x = 358 + j * 352 + 63 * k + 30 * h
                        top = y - 29 + 30 * m
                        p.rect(x, top, 26, 26, BLUE if passed else ROSE, 4)
                        if not passed:
                            p.line(x + 4, top + 22, x + 22, top + 4, RED, 3)
        a, b = study["counts"][mode][-1]
        p.text(1142, y + 12, f"{a}/{b}", 37, BLUE, bold=True)
    p.text(640, 610, "Five searches per model and condition, with two edits per round.", 24, GRAY)
    return p


def layouts(data):
    """Order two tokens and three heads both ways, then show the four measured combinations."""
    p = Graphic(615, "Matching readers and writers",
                "The two diagonal cells avoid a layout conversion. In seven paired rounds the median "
                "penalty for using different orders was 7.03 ms at 20 steps and 11.62 ms at 32.")
    p.header("Cache layout", "One order for writing and reading",
             "Matching the two orders lets attention read the keys and values where the GPU wrote them.")
    p.text(46, 259, "Write order", 25, GRAY, "start", True)
    p.text(236, 259, "Three heads (A, B, C) and two tokens (1, 2)", 23, GRAY, "start")
    p.text(955, 250, "Read by head", 24, GRAY, bold=True)
    p.text(1150, 250, "Read by token", 24, GRAY, bold=True)
    medians = {(r["writer"], r["reader"]): float(r["median_ms"]) for r in table("h20_layout")}
    for i, writer in enumerate(("head", "token")):
        top = 285 + 106 * i
        p.text(46, top + 48, f"By {writer}", 29, INK, "start", True)
        order = ["A1", "A2", "B1", "B2", "C1", "C2"] if i == 0 else ["A1", "B1", "C1", "A2", "B2", "C2"]
        for k, item in enumerate(order):
            left = 236 + k * 96 + (k // (i + 2)) * 10
            bg, fg = {"A": (BLUE, WHITE), "B": (ICE, BLUE), "C": (FOG, INK)}[item[0]]
            p.rect(left, top, 91, 76, bg, 6)
            p.text(left + 45, top + 49, item, 31, fg, bold=True)
        for j, reader in enumerate(("head", "token")):
            cx = 955 + 195 * j
            bg, fg = (ICE, BLUE) if i == j else (ROSE, RED)
            entrance(p.rect(cx - 91, top, 182, 76, bg, 7), 0.18 * (i + j))
            p.text(cx, top + 34, f"{medians[writer, reader]:.2f} ms", 27, fg, bold=True)
            p.text(cx, top + 62, "Shared" if i == j else "Copy", 21, fg)
    p.line(46, 492, 1238, 492)
    p.text(640, 537, "Median of three rounds on H20 at 20 steps. Each conversion moves 44.44 MiB per image.", 25, GRAY)
    a, b = (data["layout_cost"][r] for r in ("source20", "confirm32"))
    p.text(640, 581, f"In seven separate rounds, copies cost {a['penalty_ms']:.2f} ms at 20 steps "
           f"and {b['penalty_ms']:.2f} ms at 32.", 27, BLUE, bold=True)
    return p


def deadline(data):
    """Compare latency and quality against the same 16-step reference."""
    trials = {r["steps"]: r for r in data["sweep"] if r["cfg"] == 4.8}
    x, y = trials[16], trials[20]
    change = data["step_contrasts"][0]
    lo, hi = change["delta_fid_ci"]
    p = Graphic(588, "Four extra prediction steps in less time",
                "On one H20, 20 steps with our cache take less time than 16 with the released cache. "
                "The paired interval for the change in FID lies below zero.")
    p.header("Prediction schedule", "Four extra steps in less time",
             "We timed each request through decoding. Lower FID means a closer match to real images.")
    p.text(45, 256, "Generator", 24, GRAY, "start", True)
    p.text(324, 256, "Time per image on H20", 24, GRAY, "start", True)
    p.text(1152, 256, "FID", 24, GRAY, bold=True)
    for i, (label, ms, score) in enumerate([("LPD · 16 steps", x["released"], x["reported_fid"]),
                                            ("Ours · 20 steps", y["range_ms"], y["reported_fid"])]):
        top = 283 + i * 95
        width = ms * 4.05
        p.text(45, top + 45, label, 30, INK, "start", True)
        entrance(p.rect(324, top, width, 67, "url(#ocean)" if i else ICE, 7), 0.2 * i)
        p.text(304 + width, top + 45, f"{ms:.2f} ms", 30, WHITE if i else BLUE, "end", True)
        p.text(1152, top + 45, f"{score:.4f}", 33, BLUE if i else GRAY, bold=True)
    p.line(45, 474, 1235, 474)
    p.text(45, 534, f"{x['released'] - y['range_ms']:.2f} ms faster", 34, BLUE, "start", True)
    p.text(1235, 534, f"FID fell by {abs(change['delta_fid']):.3f}  (paired 95% interval "
           f"{-hi:.3f} to {-lo:.3f})", 28, BLUE, "end", True)
    return p


def build(data, out):
    out.mkdir(parents=True, exist_ok=True)
    for gpu in (False, True):
        navigation(gpu).save(out / ("gpu.svg" if gpu else "cpu.svg"))
    for draw in (overview, layouts, deadline, replay, regroup, batches, boundary, transfer, feedback):
        draw(data).save(out / f"{draw.__name__}.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(json.loads(args.data.read_text(encoding="utf8")), args.out)


if __name__ == "__main__":
    main()
