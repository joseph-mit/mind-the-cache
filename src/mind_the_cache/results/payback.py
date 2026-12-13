"""Illustrate how many single-image requests repay the cost of recording CUDA Graphs."""

from pathlib import Path
from xml.etree import ElementTree as ET

from mind_the_cache.results.studies import execution


def draw(path: Path) -> None:
    """Draw setup plus n times warm latency, using the medians of six processes."""
    data = execution()
    eager, replay = (data["modes"][m] for m in ("ordinary_normal", "step_graph"))
    speedup = eager["ms"] / replay["ms"]
    count = 8

    def cost(mode, n):
        return mode["setup_s"] + n * mode["ms"] / 1000

    first = next(n for n in range(count + 1) if cost(replay, n) < cost(eager, n))
    left, right, bottom = 604, 1084, 394

    def x(n):
        return left + (right - left) * n // count

    def y(seconds):
        return round(bottom - 150 * seconds, 2)

    blue, red, gray, ink = "#1559c5", "#c03536", "#546881", "#192434"
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1280 510", width="1280", height="510", role="img"
    )
    ET.SubElement(svg, "title").text = "When does step replay pay for itself?"
    ET.SubElement(svg, "desc").text = (
        f"On H20, replay reduced median latency from {eager['ms']:.2f} to {replay['ms']:.2f} ms. "
        f"Including setup, replay has a lower estimated total time from image {first} onward."
    )
    defs = ET.SubElement(svg, "defs")
    gradient = ET.SubElement(defs, "linearGradient", id="blue", x2="0%", y2="100%")
    for offset, color in [("0%", "#0b326f"), ("55%", "#1656cb"), ("100%", "#659fff")]:
        ET.SubElement(gradient, "stop", offset=offset, **{"stop-color": color})
    ET.SubElement(svg, "rect", width="1280", height="510", fill="#ffffff")
    text = ET.SubElement(svg, "g", **{"font-family": "Arial, Liberation Sans, sans-serif"})

    def label(cx, cy, value, size, color=ink, anchor="middle", **attrs):
        node = ET.SubElement(
            text,
            "text",
            x=f"{cx:g}",
            y=f"{cy:g}",
            fill=color,
            **{"text-anchor": anchor, "font-size": str(size)},
            **attrs,
        )
        node.text = str(value)

    label(269, 96, "STEP REPLAY", 20, gray, **{"letter-spacing": "5"})
    label(262, 260, f"{speedup:.2f}×", 168, "url(#blue)", **{"letter-spacing": "-9"})
    label(269, 316, "speedup over eager PyTorch", 30)
    label(269, 375, f"{eager['ms']:.2f} → {replay['ms']:.2f} ms per image", 26, gray)
    label(269, 414, "NVIDIA H20  ·  20 steps", 24, gray)

    label(left, 55, "Estimated time including setup", 29, ink, "start")
    for seconds in (0, 0.5, 1, 1.5, 2):
        height = str(y(seconds))
        ET.SubElement(
            svg,
            "line",
            x1=str(left),
            x2=str(right),
            y1=height,
            y2=height,
            stroke="#d4dfeb",
            **{"stroke-width": "1.5" if seconds else "2.5"},
        )
        label(left - 16, y(seconds) + 8, f"{seconds:.1f} s", 23, gray, "end")
    for n in range(0, count + 1, 2):
        label(x(n), bottom + 39, n, 25, red if n == first else gray)
    label((left + right) / 2, 479, "Images generated one at a time", 25, gray)

    # The full chart also works in viewers that ignore SVG animation.
    clip = ET.SubElement(defs, "clipPath", id="reveal")
    curtain = ET.SubElement(clip, "rect", x=str(left - 10), y="0", width="500", height="415")
    pause = x(first) - left + 18
    ET.SubElement(
        curtain,
        "animate",
        attributeName="width",
        dur="3s",
        fill="freeze",
        values=f"18;{pause};{pause};500",
        keyTimes="0;0.40;0.60;1",
    )
    plot = ET.SubElement(svg, "g", **{"clip-path": "url(#reveal)"})
    corners = [(eager, first), (eager, count), (replay, count), (replay, first)]
    points = " ".join(f"{x(n)},{y(cost(mode, n))}" for mode, n in corners)
    ET.SubElement(plot, "polygon", points=points, fill="#e3efff")
    ET.SubElement(
        plot,
        "line",
        x1=str(x(first)),
        x2=str(x(first)),
        y1="157",
        y2=str(bottom),
        stroke=red,
        **{"stroke-width": "2.5", "stroke-dasharray": "6 6"},
    )
    label(x(first), 141, f"Image {first}", 24, red)
    for name, mode, color in (("Eager", eager, gray), ("Replay", replay, blue)):
        end = y(cost(mode, count))
        ET.SubElement(
            plot,
            "line",
            x1=str(left),
            x2=str(right),
            y1=str(y(cost(mode, 0))),
            y2=str(end),
            stroke=color,
            **{"stroke-width": "5"},
        )
        for n in range(count + 1):
            ET.SubElement(
                plot,
                "circle",
                cx=str(x(n)),
                cy=str(y(cost(mode, n))),
                r="6",
                fill=color,
                stroke="white",
                **{"stroke-width": "2"},
            )
        label(right + 20, end - 6, name, 26, color, "start", **{"font-weight": "bold"})
        label(right + 20, end + 26, f"{cost(mode, count):.2f} s", 25, color, "start")
    label(left + 3, y(replay["setup_s"]) - 33, f"{replay['setup_s']:.2f} s setup", 22, blue, "start")
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8")


def draw_costs(path: Path):
    """Compare three deployment choices and show whether the six runs agree."""
    scenarios = execution()["request_costs"]
    svg = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1280 502", width="1280", height="502", role="img"
    )
    ET.SubElement(svg, "title").text = "Estimated time for one to eight successive requests on H20"
    ET.SubElement(svg, "desc").text = (
        "Each column compares eager execution, preparation and replay for the same number of single-image requests. "
        "Dark cells mark the lowest estimated time. Each dot represents one campaign."
    )
    ink, blue, mid, muted, white = "#132e4c", "#144f9f", "#215b92", "#475f78", "#ffffff"
    ET.SubElement(svg, "rect", width="1280", height="502", fill=white)
    g = ET.SubElement(svg, "g", **{"font-family": "Arial, Liberation Sans, sans-serif"})

    def text(x, y, label, size=23, color=ink, bold=False, center=False):
        attrs = {
            "font-size": str(size),
            "font-weight": "bold" if bold else "normal",
            "text-anchor": "middle" if center else "start",
        }
        ET.SubElement(g, "text", x=str(x), y=str(y), fill=color, **attrs).text = str(label)

    text(26, 52, "Which sampler finishes first?", 38, bold=True)
    text(26, 89, "Estimated total time in milliseconds, including setup", 24, muted)
    text(1043, 50, "NVIDIA H20", 24, mid, True)
    text(1043, 83, "1 image per request", 21, muted)
    text(26, 140, "Requests", 22, muted, True)
    labels = {"ordinary_normal": "Eager PyTorch", "prepared": "Prepared", "step_graph": "Step replay"}
    for j, label in enumerate(labels.values()):
        text(26, 208 + 92 * j, label, 25, bold=True)
    for column, (count, choices) in enumerate(scenarios.items()):
        x = 286 + 129 * column
        text(x, 140, count, 25, muted, True, True)
        for j, key in enumerate(labels):
            y = 159 + 92 * j
            choice = choices[key]
            best = choice["lowest_estimate"]
            flags = choice["lowest_in_campaign"]
            total = choice["estimate_ms"]
            cell = ET.SubElement(g, "g")
            ET.SubElement(
                cell, "title"
            ).text = f"{labels[key]}, {count} requests, {total:.2f} ms. Lowest in {sum(flags)} of six runs."
            ET.SubElement(
                cell,
                "rect",
                x=str(x - 61),
                y=str(y),
                width="122",
                height="85",
                rx="6",
                fill=blue if best else "#edf3fa",
            )
            text(x, y + 39, f"{total:,.0f}", 29, white if best else ink, best, True)
            for i, flag in enumerate(flags):
                dot = white if best else blue
                empty = "#5483bb" if best else "#bdcde1"
                ET.SubElement(
                    cell,
                    "circle",
                    cx=str(x + 15 * i - 37.5),
                    cy=str(y + 62),
                    r="5",
                    fill=dot if flag else "none",
                    stroke=dot if flag else empty,
                    **{"stroke-width": "2"},
                )
    ET.SubElement(g, "rect", x="27", y="456", width="26", height="20", rx="3", fill=blue)
    text(67, 474, "Lowest estimate in each column", 22, muted)
    ET.SubElement(g, "circle", cx="488", cy="466", r="7", fill=blue)
    text(508, 474, "A filled dot marks the lowest estimate in one of the six runs.", 22, muted)
    ET.indent(svg)
    ET.ElementTree(svg).write(path, encoding="utf-8")
