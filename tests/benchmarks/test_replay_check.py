"""Paired-request accounting and process isolation, with a small CPU sampler."""

from copy import deepcopy
import hashlib
import json

import pytest
import torch

from mind_the_cache.benchmarks.extended import launch, replay_check as check


def test_classes_are_balanced_and_seeds_are_unique():
    rows = [check.request(i, 41) for i in range(1000)]
    assert sorted(r["label"] for r in rows) == list(range(1000))
    assert len({r["seed"] for r in rows}) == 1000


def test_fixed_requests_ignore_prior_rng_and_reuse_buffers_safely():
    orders = [list(range(256)), list(reversed(range(256)))]
    buffer = torch.empty(1, 256, dtype=torch.long)

    def sample(labels, positions):
        return buffer.copy_(positions + labels + torch.randint(2048, (1, 256)))

    def decode(ids):
        return torch.zeros((1, 3, 256, 256))

    with torch.random.fork_rng(devices=[]):
        first = check.collect(sample, decode, orders, 2, 41, "cpu")
        torch.rand(937)
        second = check.collect(sample, decode, orders, 2, 41, "cpu")
    assert first == second
    assert first[0]["token_sha256"] != first[1]["token_sha256"]
    assert first[0]["rgb_sha256"] == hashlib.sha256(bytes([128]) * (3 * 256 * 256)).hexdigest()


def test_invalid_samples_stop_the_run():
    orders = [list(range(256))]
    sample = lambda label, pos: pos
    with pytest.raises(ValueError, match="own order"):
        check.collect(sample, None, orders, 2, 41, "cpu")
    with pytest.raises(ValueError, match="spatial order"):
        check.collect(sample, None, [[0] * 256], 1, 41, "cpu")
    with torch.random.fork_rng(devices=[]):
        with pytest.raises(ValueError, match="tokens"):
            check.collect(lambda label, pos: pos + 16384, None, orders, 1, 41, "cpu")
        with pytest.raises(ValueError, match="decoded image"):
            check.collect(sample, lambda ids: torch.full((1, 3, 256, 256), float("nan")), orders, 1, 41, "cpu")


@pytest.fixture
def records():
    record = dict(
        status="complete",
        batch=1,
        gpu="device",
        torch="test",
        cuda="test",
        assets={"orders": "a"},
        source_sha256={"model": "b"},
        cfg=4.8,
        steps=20,
        groups=[1, 255],
        seed=41,
        samples=[dict(**check.request(i, 41), token_sha256="a" * 64, rgb_sha256="b" * 64) for i in range(3)],
    )
    return [dict(deepcopy(record), mode=m, autocast_cache_enabled=(m == "ordinary_normal")) for m in check.MODES]


@pytest.mark.parametrize("key", ["order", "seed", "label", "token_sha256", "rgb_sha256"])
def test_rejects_invalid_or_unpaired_rows(records, key):
    pair = records[1]["samples"][1]
    pair[key] = "invalid"
    with pytest.raises(ValueError, match=key):
        check.compare(*records, 3)


@pytest.mark.parametrize("key", ["gpu", "assets", "source_sha256", "cfg", "steps", "groups", "seed", "mode", "status"])
def test_rejects_incompatible_workers(records, key):
    records[1][key] = "changed"
    with pytest.raises(ValueError):
        check.compare(*records, 3)


def test_output_mismatch_keeps_evidence(tmp_path, records):
    assert check.compare(*records, 3)["passed"]
    with pytest.raises(ValueError):
        check.compare(*records, 2)
    records[1]["samples"][0]["token_sha256"] = "c" * 64
    records[1]["samples"][2]["rgb_sha256"] = "d" * 64
    for record in records:
        (tmp_path / f"{record['mode']}.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="mismatch"):
        check.summarize(tmp_path, 3)
    summary = json.loads((tmp_path / "comparison.json").read_text())
    assert summary["different_orders"] == {"token": [0], "rgb": [2]}
    assert summary["token_matches"] == summary["rgb_matches"] == 2
    assert not summary["passed"]


def test_launch_separates_the_two_modes(monkeypatch, tmp_path, records):
    commands = []

    def invoke(command, log):
        commands.append(command)
        record = records[len(commands) - 1]
        assert command[command.index("--mode") + 1] == record["mode"]
        assert command[command.index("--check-pairs") + 1] == 3
        assert "--profile" not in command
        command[-1].write_text(json.dumps(record))

    monkeypatch.setattr(launch, "invoke", invoke)
    launch.check_replay(tmp_path, dict(checkpoint="w", tokenizer="d", orders="o"), "H20", 3)
    assert len(commands) == 2
    assert commands[0][:-4] == commands[1][:-4]
    assert json.loads((tmp_path / "comparison.json").read_text())["passed"]
