"""Keep the README animations aligned with the released schedule and timings."""

from pathlib import Path
from xml.etree import ElementTree as ET

from mind_the_cache.results import payback, studies

FIGURES = Path(__file__).resolve().parents[2] / "docs" / "figures"
SVG = "{http://www.w3.org/2000/svg}"


def test_replay_estimates(tmp_path):
    data = studies.execution()
    step = data["modes"]["step_graph"]
    assert step["timed_requests"] == 180
    assert round(step["slowest_ms"], 2) == 58.83
    counts = data["contrasts"]["ordinary_normal/step_graph"]["faster_with_setup"]
    assert (counts["4"], counts["6"]) == (4, 6)
    output = tmp_path / "payback.svg"
    payback.draw(output)
    assert output.read_bytes() == (FIGURES / output.name).read_bytes()


def test_patch_reveals_follow_the_cache_writes():
    schedule = studies.document("illustration")
    hero = ET.parse(FIGURES / "hero.svg")
    photos = hero.findall(f"{SVG}image")
    assert len(photos) == 3
    for photo in photos:
        left, top = float(photo.get("x")), float(photo.get("y"))
        width = float(photo.get("width"))
        covers = []
        writes = []
        for rect in hero.findall(f"{SVG}rect"):
            x, y = float(rect.get("x", "0")) - left, float(rect.get("y", "0")) - top
            if not 0 <= x + float(rect.get("width", "0")) / 2 < width:
                continue
            animation = rect.find(f"{SVG}animate[@attributeName='opacity']")
            if animation is None:
                continue
            start = float(animation.get("keyTimes").split(";")[1])
            if y >= width:
                writes.append(start)
            elif y >= 0 and rect.get("fill") != "none":
                index = 16 * round(16 * y / width) + round(16 * x / width)
                covers.append((index, start))
        assert len(writes) == len(schedule["group_sizes"])
        starts = [t for t, size in zip(writes, schedule["group_sizes"]) for _ in range(size)]
        assert sorted(covers) == sorted(zip(schedule["spatial_order"], starts))


def test_three_sampler_estimates(tmp_path):
    output = tmp_path / "request_costs.svg"
    payback.draw_costs(output)
    assert output.read_bytes() == (FIGURES / output.name).read_bytes()


def test_front_page_embeds_all_animations_and_diagrams():
    import re

    readme = (FIGURES.parents[1] / "README.md").read_text(encoding="utf8")
    linked = set(re.findall(r'(?:src="|\]\()docs/figures/([\w-]+)\.svg', readme))
    animated = {"hero", "payback", "tile-speed", "tile-step", "tile-layer", "tile-cache", "tile-search", "tile-quality"}
    assert animated | {"overview", "replay", "regroup", "reader_batch", "reader_transfer", "request_costs"} <= linked
    for name in linked:
        graphic = ET.parse(FIGURES / f"{name}.svg")
        if name in animated:
            assert graphic.find(f".//{SVG}animate") is not None, f"No animation in {name}"


def test_cpu_and_gpu_cards_and_all_web_panels_are_linked():
    readme = (FIGURES.parents[1] / "README.md").read_text(encoding="utf8")
    for name, target in [("cpu", "reproduce"), ("gpu", "collect-new-measurements")]:
        assert f'<a href="#{target}"><img src="docs/figures/web/{name}.svg"' in readme
    for path in (FIGURES / "web").glob("*.svg"):
        assert f"docs/figures/web/{path.name}" in readme
        ET.parse(path)
