"""webui-run.cmd, the installation check and the start of the server."""

import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import types
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from kyoko.server import __main__ as start

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_install", ROOT / "scripts/check_install.py")
check_install = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_install)


def test_find_problems():
    def installed(name):
        if name == "gone":
            raise PackageNotFoundError(name)
        return {"torch": "2.7.0+cu128", "old": "1.0"}[name]

    text = "--extra-index-url https://x/y\ntorch==2.7.0\ngone\r\nold==1.1\nold\n"
    assert check_install.find_problems(text, installed) == ["gone is not installed", "old is 1.0, needed is 1.1"]
    assert check_install.find_problems((ROOT / "requirements.txt").read_text(encoding="utf-8")) == []


def test_port_in_use():
    with socket.create_server(("127.0.0.1", 0)) as used:
        port = used.getsockname()[1]
        assert f"port {port}" in start.port_problem("127.0.0.1", port)
        assert start.main(["--ckpt-dir", "nowhere", "--port", str(port)]) == 1
    assert start.port_problem("127.0.0.1", port) is None


def test_open_page(monkeypatch):
    opened = []
    monkeypatch.setattr(start.webbrowser, "open", opened.append)
    start.open_page(types.SimpleNamespace(started=True, should_exit=False), "a")
    start.open_page(types.SimpleNamespace(started=False, should_exit=True), "b")
    assert opened == ["a"]


FAKE_SERVER = "import json, sys\nprint('ARGS', json.dumps(sys.argv[1:]))\nsys.exit(3 if '--fail' in sys.argv else 0)\n"


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
class TestScript:
    """In a copy with a stand-in server and installation check. No packages are installed."""

    @pytest.fixture
    def run(self, tmp_path):
        folder = tmp_path / "with space & (sign)" / "kyoko"
        (folder / "kyoko/server").mkdir(parents=True)
        (folder / "kyoko/server/__main__.py").write_text(FAKE_SERVER)
        (folder / "scripts").mkdir()
        (folder / "requirements.txt").write_text("")
        shutil.copy(ROOT / "webui-run.cmd", folder)

        def run(*args, check="", user=None, path=None):
            (folder / "scripts/check_install.py").write_text(check)
            (folder / "webui-user.cmd").write_text(user if user is not None else f'set "PYTHON={sys.base_prefix}\\python.exe"\n')
            system = os.environ["SystemRoot"]
            env = {**os.environ, "KYOKO_NO_PAUSE": "1", "PATH": path or f"{system}\\System32"}
            done = subprocess.run([str(folder / "webui-run.cmd"), *args], env=env, capture_output=True, text=True, timeout=120, cwd=tmp_path)
            return done.returncode, done.stdout + done.stderr

        run.folder = folder
        return run

    def test_start(self, run):
        code, out = run()
        assert code == 1 and "there is no folder" in out
        near = run.folder.parent / "stable-diffusion-webui/models"
        for name in ("Stable-diffusion", "Lora", "ESRGAN"):
            (near / name).mkdir(parents=True)
        code, out = run("--port", "7870")
        assert code == 0 and "Creating .venv" in out, out
        args = out[out.index("ARGS"):]
        for text in ("--ckpt-dir", "Stable-diffusion", "--lora-dir", "ESRGAN", '"--autolaunch", "--port", "7870"', "--wildcards-dir"):
            assert text in args
        assert (run.folder / "wildcards").is_dir()
        assert "RealESRGAN" not in args and "embeddings" not in args

        (run.folder / "models/Stable-diffusion").mkdir(parents=True)  # the own folder is first
        code, out = run()
        assert code == 0 and "Creating" not in out and "Lora" not in out
        code, out = run("--fail")
        assert code == 1 and "stopped with an error" in out

        # 1: install and check again, 2: stop
        marker = "import pathlib, sys\np = pathlib.Path('checked')\nif not p.exists():\n    p.touch()\n    sys.exit(1)\n"
        code, out = run(check=marker)
        assert code == 0 and "Installing the packages" in out and "ARGS" in out
        code, out = run(check="import sys\nsys.exit(2)")
        assert code == 1 and "Installing" not in out and "ARGS" not in out

        (run.folder / ".venv/pyvenv.cfg").write_text("home = C:\\nowhere\nversion = 3.11.0\n")
        code, out = run()
        assert code == 1 and "does not start" in out and (run.folder / ".venv").exists()

    def test_no_python(self, run):
        (run.folder / "models/Stable-diffusion").mkdir(parents=True)
        code, out = run(user='set "PYTHON=C:\\nowhere\\python.exe"\n')
        assert code == 1 and "Python 3.11 was not found" in out and not (run.folder / ".venv").exists()
