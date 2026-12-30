"""webui-run.cmd, webui-run.sh, the installation check and the start of the server."""

import importlib.util
import json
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


def test_check_without_card(monkeypatch, capsys):
    if sys.version_info[:2] != (3, 11):
        pytest.skip("needs Python 3.11")
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert check_install.main() == 2 and "no NVIDIA" in capsys.readouterr().out
    assert check_install.main("cpu") == 0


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
class TestCmd:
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


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
class TestSh:
    """As TestCmd. PATH has only the tools the script needs, so nothing is downloaded and no driver is found."""

    @pytest.fixture
    def run(self, tmp_path):
        folder = tmp_path / "with space & $(sign)" / "kyoko"
        (folder / "kyoko/server").mkdir(parents=True)
        (folder / "kyoko/server/__main__.py").write_text(FAKE_SERVER)
        (folder / "scripts").mkdir()
        (folder / "requirements.txt").write_text("")
        shutil.copy(ROOT / "webui-run.sh", folder)
        tools = tmp_path / "tools"
        tools.mkdir()
        for name in ("bash", "cat", "dirname", "readlink", "mkdir", "rm", "mv", "grep", "uname", "tar", "gzip", "sha256sum"):
            (tools / name).symlink_to(shutil.which(name))

        def run(*args, check="", user=f'PYTHON="{sys.executable}"\n', device="cpu", **env):
            (folder / "scripts/check_install.py").write_text(check)
            (folder / "webui-user.sh").write_text(user)
            device = ["--device", device] if device else []
            done = subprocess.run([str(folder / "webui-run.sh"), *device, *args], env={"PATH": str(tools), "HOME": str(tmp_path), **env},
                                  capture_output=True, text=True, timeout=120, cwd=tmp_path)
            return done.returncode, done.stdout + done.stderr

        run.folder, run.tools = folder, tools
        return run

    def tool(self, run, name, text):
        (run.tools / name).write_text(f"#!/usr/bin/env bash\n{text}\n")
        (run.tools / name).chmod(0o755)

    def test_start(self, run):
        code, out = run()
        assert code == 1 and "there is no folder" in out
        near = run.folder.parent / "stable-diffusion-webui/models"
        for name in ("Stable-diffusion", "Lora", "ESRGAN"):
            (near / name).mkdir(parents=True)
        code, out = run("--port", "7870")
        assert code == 0 and "Creating .venv" in out, out
        args = json.loads(out[out.index("ARGS") + 5:])
        assert args[args.index("--ckpt-dir") + 1] == str(near / "Stable-diffusion")
        assert args[args.index("--wildcards-dir") + 1] == str(run.folder / "wildcards")
        assert "--lora-dir" in args and args.count("--upscaler-dir") == 1 and "--embeddings-dir" not in args
        assert args[-4:] == ["--device", "cpu", "--port", "7870"] and "--autolaunch" not in args
        assert (run.folder / "wildcards").is_dir()

        (run.folder / "models/Stable-diffusion").mkdir(parents=True)  # the own folder is first
        user = 'SERVER_ARGS="--port 7871 --out *"\n'
        code, out = run("--ckpt", "a b", user=user, DISPLAY=":0")
        assert code == 0 and "Creating" not in out and "Lora" not in out
        assert '"--autolaunch", "--port", "7871", "--out", "*", "--device", "cpu", "--ckpt", "a b"' in out
        assert run("--fail")[0] == 3

        link = run.folder.parent / "link.sh"  # started through a link
        link.symlink_to(run.folder / "webui-run.sh")
        done = subprocess.run([str(link), "--device", "cpu"], env={"PATH": str(run.tools)}, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0 and "ARGS" in done.stdout

        code, out = run(check="import sys\nsys.exit(2)")
        assert code == 1 and "Installing" not in out and "ARGS" not in out

        python = run.folder / ".venv/bin/python"
        python.unlink()
        python.symlink_to("/nowhere/python3.11")
        code, out = run()
        assert code == 1 and "does not start" in out and "Creating" not in out

    def test_install(self, run):
        """The stand-in for pip writes down its arguments."""
        (run.folder / "models/Stable-diffusion").mkdir(parents=True)
        assert run()[0] == 0
        (run.folder / "requirements.txt").write_text("--extra-index-url https://x/cu128\ntorch==2.7.0\ntorchvision==0.22.0\nnumpy\n")
        site = run.folder / ".venv/lib/python3.11/site-packages"
        shutil.rmtree(site / "pip")
        (site / "pip").mkdir()
        (site / "pip/__init__.py").write_text("")
        (site / "pip/__main__.py").write_text("import os, sys\nassert os.path.isdir(os.environ['TMPDIR'])\nprint('PIP', *sys.argv[1:])\n")
        marker = "import pathlib, sys\np = pathlib.Path('checked')\nif not p.exists():\n    p.touch()\n    sys.exit(1)\np.unlink()\n"
        code, out = run(check=marker)
        assert code == 0 and "ARGS" in out
        assert "PIP install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0 torchvision==0.22.0 --dis" in out
        assert "PIP install -r requirements.txt" in out and not (run.folder / ".venv/tmp").exists()

        code, out = run(check=marker, device="cuda")
        assert code == 0 and "whl/cpu" not in out and "PIP install -r requirements.txt" in out and "uninstall" not in out
        (site / "torch-2.7.0+cpu.dist-info").mkdir()  # a card was added
        assert "PIP uninstall -y torch torchvision" in run(device="cuda")[1]
        assert "PIP uninstall" not in run(device="cpu")[1]

        (site / "pip/__main__.py").write_text("raise SystemExit(1)")
        code, out = run(check="import sys\nsys.exit(1)")
        assert code == 1 and "packages were not installed" in out and "ARGS" not in out

    def test_device(self, run):
        (run.folder / "models/Stable-diffusion").mkdir(parents=True)
        self.tool(run, "nvidia-smi", "exit 0")
        check = "import sys\nprint('CHECK', sys.argv[1])"
        code, out = run(device=None, check=check)
        assert code == 0 and "CHECK cuda" in out and '"--device", "cuda"' in out
        assert "CHECK cpu" in run("--device=cpu", device=None, check=check)[1]
        assert "CHECK cpu" in run(device=None, check=check, user=f'PYTHON="{sys.executable}"\nSERVER_ARGS="--device cpu"\n')[1]

    def test_no_python(self, run):
        (run.folder / "models/Stable-diffusion").mkdir(parents=True)
        code, out = run(user="PYTHON=/nowhere/python\n")
        assert code == 1 and "is not a Python 3.11" in out
        code, out = run(user="")
        assert code == 1 and "curl or wget is needed" in out
        self.tool(run, "curl", 'while [ "$1" != -o ]; do shift; done; echo damaged > "$2"')
        code, out = run(user="")
        assert code == 1 and "Python is damaged" in out
        assert not (run.folder / ".venv").exists() and not (run.folder / ".python").exists()
