"""An incomplete cache experiment must be visible to the caller."""

import argparse
import json

import pytest

from mind_the_cache.benchmarks import request


@pytest.mark.parametrize("strict,missing,code", [(True, True, 1), (False, True, 0), (True, False, 0)])
def test_missing_candidate_is_recorded(monkeypatch, tmp_path, strict, missing, code):
    parser = argparse.ArgumentParser()
    request.add_arguments(parser)
    args = parser.parse_args(["--out", str(tmp_path / "trial.json")] + (["--require-all"] if strict else []))
    monkeypatch.setattr(request, "resolve", lambda *a, **k: dict(orders="orders"))
    monkeypatch.setattr(request, "manifest", lambda *a: {})
    medians = dict.fromkeys(["released", "HH-indexed", "HH-masked"], 1.0)
    if missing:
        del medians["HH-masked"]
    monkeypatch.setattr(request, "evaluate", lambda *a: dict(median_full_ms=medians, failures={}))
    assert request.run(args) == code
    result = json.loads((tmp_path / "trial.manifest.json").read_text())
    assert result["missing"] == (["HH-masked"] if missing else [])
    assert result["status"] == ("incomplete" if missing else "complete")
