import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "reproduce.sh"


def run(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def test_script_parses():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_help_lists_the_modes():
    result = run("--help")
    assert result.returncode == 0
    for mode in ("./reproduce.sh --gpu", "--grid", "--tiles", "--fid", "--no-install", "--out"):
        assert mode in result.stdout


@pytest.mark.parametrize("args", [("--fid",), ("--unknown",)])
def test_bad_options_stop_before_any_work(args):
    result = run(*args)
    assert result.returncode == 2


def test_existing_output_folder_is_never_reused(tmp_path):
    result = run("--no-install", "--out", str(tmp_path))
    assert result.returncode == 2
    assert "already exists" in result.stderr


@pytest.mark.parametrize("argument", ["", "0", "-3", "1.5", "50001", "7x", "100000000000000000001"])
def test_check_replay_validates_the_count_before_installing(argument):
    result = run("--check-replay", argument)
    assert result.returncode == 2
    assert "1 to 50000" in result.stderr
    assert "Installing" not in result.stdout
