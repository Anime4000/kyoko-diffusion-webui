"""Clone the reference code used by tests/parity into .refs/ at the commits A1111 pins."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = {
    "k-diffusion": ("https://github.com/crowsonkb/k-diffusion.git", "ab527a9a6d347f364e3d185ba6d714e22d80cb3c"),
    "generative-models": ("https://github.com/Stability-AI/generative-models.git", "45c443b316737a4ab6e40413d7794a7f5657c19f"),
}

for name, (url, commit) in REFS.items():
    path = ROOT / ".refs" / name
    if not path.exists():
        subprocess.run(["git", "clone", url, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "-q", commit], check=True)
    print(f"{name}: {commit[:10]}")
