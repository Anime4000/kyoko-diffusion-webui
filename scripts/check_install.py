"""Used by webui-run.cmd and webui-run.sh. The argument "cpu" allows a computer without NVIDIA card. Exit code 0: ready, 1: packages are missing, 2: a problem that installing does not solve."""

import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def find_problems(text: str, installed=version) -> list[str]:
    problems = []
    for name, wanted in re.findall(r"^([A-Za-z][\w.-]*)(?:==(\S+))?\s*$", text, re.M):
        try:
            found = installed(name)
        except PackageNotFoundError:
            problems.append(f"{name} is not installed")
            continue
        if wanted and found.split("+")[0] != wanted:  # torch is 2.7.0+cu128
            problems.append(f"{name} is {found}, needed is {wanted}")
    return problems


def main(device: str = "cuda") -> int:
    if sys.version_info[:2] != (3, 11):
        print(f"Error: .venv has Python {sys.version.split()[0]}, needed is 3.11. Delete the folder .venv and start again.")
        return 2
    if problems := find_problems(REQUIREMENTS.read_text(encoding="utf-8")):
        print("\n".join(problems))
        return 1
    try:
        import torch
    except (ImportError, OSError) as error:
        print(f"Error: Torch does not start: {error}")
        return 2
    if device == "cpu":
        print(f"Python {sys.version.split()[0]}, Torch {torch.__version__}, on the CPU")
        return 0
    if not torch.cuda.is_available():
        print(f"Error: Torch {torch.__version__} finds no NVIDIA graphics card. Update the driver, or delete the folder .venv if Torch is a CPU version.")
        return 2
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"Python {sys.version.split()[0]}, Torch {torch.__version__}, {torch.cuda.get_device_name(0)} with {memory:.0f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
