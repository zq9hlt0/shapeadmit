import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from shapeadmit.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BASE = EXAMPLES / "baseline.json"
NEW = EXAMPLES / "replacement.json"
REQUEST = EXAMPLES / "request.json"


def command(*args):
    return [sys.executable, "-m", "shapeadmit", *map(str, args)]


@pytest.mark.parametrize(
    "args,code",
    [
        (("compare", BASE, NEW), 1),
        (("compare", NEW, BASE), 0),
        (("check", BASE, REQUEST), 0),
        (("check", NEW, REQUEST), 1),
    ],
)
def test_reports(args, code):
    run = subprocess.run(command(*args), check=False, capture_output=True, timeout=10)
    assert run.returncode == code and not run.stderr
    assert json.loads(run.stdout)["schema"].startswith("shapeadmit-")


@pytest.mark.parametrize(
    "payload",
    [
        b"{}",
        b'{"inputs":{},"inputs":{}}',
        b"NaN",
        b"\xff",
        b"[" * 25000,
        b" " * (256 * 1024 + 1),
        b"1" * 9999,
    ],
)
def test_bad_file(tmp_path, payload):
    doc = tmp_path / "bad.json"
    doc.write_bytes(payload)
    cli = subprocess.run(
        command("compare", BASE, doc), check=False, capture_output=True, timeout=10
    )
    assert cli.returncode == 2 and not cli.stdout and b"Traceback" not in cli.stderr


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no POSIX FIFO")
def test_pipe_is_rejected_without_waiting(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    cli = subprocess.run(
        command("check", BASE, fifo), check=False, capture_output=True, timeout=3
    )
    assert cli.returncode == 2 and not cli.stdout


@pytest.mark.skipif(
    not Path("/dev/full").is_char_device(), reason="no full character device"
)
def test_report_write_failure():
    with open("/dev/full", "wb") as full:
        cli = subprocess.run(
            command("compare", BASE, BASE),
            check=False,
            stdout=full,
            stderr=subprocess.PIPE,
            timeout=5,
        )
    assert cli.returncode == 2 and not cli.stderr


def test_importable_main_does_not_redirect(monkeypatch):
    class Broken(io.StringIO):
        def flush(self):
            raise OSError("failure")

    stdout = Broken()
    monkeypatch.setattr(sys, "stdout", stdout)
    assert main(["compare", str(BASE), str(BASE)]) == 2
    assert sys.stdout is stdout


@pytest.mark.parametrize(
    "payload, expected",
    [
        (None, "baseline: cannot read: No such file or directory"),
        (b"\xff", "baseline: not UTF-8"),
        (b'{"schema":\n oops}', "baseline: invalid JSON at line 2 column 2: "),
        (b"[" * 200000, "baseline: JSON nested too deeply"),
    ],
)
def test_input_errors_name_the_cause(tmp_path, capsys, payload, expected):
    path = tmp_path / "contract.json"
    if payload is not None:
        path.write_bytes(payload)
    assert main(["compare", str(path), str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected in captured.err
