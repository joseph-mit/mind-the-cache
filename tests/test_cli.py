"""The command line: every command has help, and the light commands avoid PyTorch."""
import subprocess
import sys

import pytest

from mind_the_cache.cli import COMMANDS, main


def test_top_level_help_lists_every_command(capsys):
    assert main(["--help"]) == 0
    text = capsys.readouterr().out
    assert all(name in text for name in COMMANDS)


def test_unknown_command_is_an_error(capsys):
    assert main(["no-such-command"]) == 2


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_every_command_has_help(command):
    completed = subprocess.run([sys.executable, "-m", "mind_the_cache", command, "--help"],
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert "usage" in completed.stdout.lower()


def test_prepare_rejects_a_file_with_the_wrong_digest(tmp_path):
    fake = tmp_path / "lpd_l_256.pth"
    fake.write_bytes(b"not the released checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        main(["prepare", "--home", str(tmp_path / "home"), "--local", f"checkpoint={fake}",
              "tokenizer=x", "orders=x", "orders_32=x"])
    assert not (tmp_path / "home" / "assets.json").exists()
