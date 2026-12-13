"""The demo viewer without a GPU: trace validation, class mapping and the local server.

The fixtures below exercise the trace viewer. The browser tour has separate recordings.
"""
import base64
import io
import json
import threading
import urllib.request

import pytest

from mind_the_cache.cache.schedule import load_groups
from mind_the_cache.demo import server, trace


def png():
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (31, 63, 115)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def fixture_trace(times=None):
    groups = load_groups(256, 20)
    times = times or {"released": 240.0, "HH-indexed": 190.0, "HH-masked": 160.0}
    runs = []
    for name, total in times.items():
        steps = [total * (i + 1) / (len(groups) + 1) for i in range(len(groups))]
        runs.append(dict(implementation=name, label=name, step_end_ms=steps, decode_end_ms=total,
                         tokens_sha256="0" * 64, image_png_base64=png()))
    return dict(schema=trace.SCHEMA, created="fixture", gpu="fixture", torch="fixture", package_version="test",
                class_id=258, class_name="Samoyed", seed=0, order_offset=0, steps=20, cfg=4.8, groups=groups,
                order=list(range(256)), runs=runs, token_agreement={"released|HH-masked": True})


def test_class_mapping_accepts_ids_and_exact_names_only():
    assert trace.resolve_class("258") == (258, "Samoyed")
    assert trace.resolve_class("samoyed") == (258, "Samoyed")
    for bad in ("1000", "-1", "samoyed dog", "dog"):
        with pytest.raises(ValueError):
            trace.resolve_class(bad)


def test_fastest_run_and_completion_come_from_the_recorded_timestamps():
    rows = trace.summary(trace.validate(fixture_trace()))
    fastest = [r for r in rows if r["fastest"]]
    assert len(fastest) == 1 and fastest[0]["implementation"] == "HH-masked"
    assert fastest[0]["completion_ms"] == min(r["completion_ms"] for r in rows) == 160.0


@pytest.mark.parametrize("damage", [
    lambda t: t["runs"][0]["step_end_ms"].reverse(),
    lambda t: t["runs"][0].update(decode_end_ms=1.0),
    lambda t: t["runs"][0].update(image_png_base64="bm90IGEgcG5n"),
    lambda t: t.update(class_name="tench"),
    lambda t: t["order"].__setitem__(0, 1),
    lambda t: t["runs"].append(dict(t["runs"][0])),
    lambda t: t["token_agreement"].update({"released|missing": True}),
])
def test_inconsistent_traces_are_rejected(damage):
    data = fixture_trace()
    damage(data)
    with pytest.raises(ValueError):
        trace.validate(data)


def test_server_binds_locally_and_serves_page_schedule_and_traces(tmp_path):
    (tmp_path / "samoyed.json").write_text(json.dumps(fixture_trace()))
    httpd = server.build_server("127.0.0.1", 0, [tmp_path])
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Mind the Cache" in page and "<script>" in page
        for file in ("demo_assets/style.css", "demo_assets/app.js", "demo_assets/run-292.js"):
            assert file in page
            with urllib.request.urlopen(base + "/" + file) as response:
                assert response.status == 200 and response.read()
        for file in ("demo_assets/../server.py", "demo_assets/missing.js"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(base + "/" + file)
        assert "no-traces" in urllib.request.urlopen(base + "/traces").read().decode()
        schedule = json.loads(urllib.request.urlopen(base + "/api/schedule?steps=20").read())
        assert schedule["rows"][3] == dict(past=4, added=4, queries=5, live=8, end=13)
        listing = json.loads(urllib.request.urlopen(base + "/api/traces").read())
        assert [t["name"] for t in listing] == ["samoyed"]
        detail = json.loads(urllib.request.urlopen(base + "/api/trace/samoyed").read())
        assert [r["implementation"] for r in detail["summary"] if r["fastest"]] == ["HH-masked"]
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/trace/../../etc/passwd")
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/schedule?steps=7")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert httpd.server_address[0] == "127.0.0.1"


def test_server_refuses_a_malformed_trace(tmp_path):
    bad = fixture_trace()
    bad["runs"][0]["decode_end_ms"] = 0.5
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        server.load_traces([tmp_path])
