"""Clone the reference code used by tests/parity into .refs/ at the commits A1111 pins. Extensions: the version that was ported."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = {
    "k-diffusion": ("https://github.com/crowsonkb/k-diffusion.git", "ab527a9a6d347f364e3d185ba6d714e22d80cb3c"),
    "generative-models": ("https://github.com/Stability-AI/generative-models.git", "45c443b316737a4ab6e40413d7794a7f5657c19f"),
    "spandrel": ("https://github.com/chaiNNer-org/spandrel.git", "v0.3.4"),
    "a1111-sd-webui-tagcomplete": ("https://github.com/DominikDoom/a1111-sd-webui-tagcomplete.git", "4170882f90b47be130a0ff9314f663c230b9153d"),
    "sd-dynamic-thresholding": ("https://github.com/mcmonkeyprojects/sd-dynamic-thresholding.git", "73e4e04565aa86237d66764ac58ffae1f7e40e48"),
    "ultimate-upscale-for-automatic1111": ("https://github.com/Coyote-A/ultimate-upscale-for-automatic1111.git", "2322caa480535b1011a1f9c18126d85ea444f146"),
    "stable-diffusion-webui-wildcards": ("https://github.com/AUTOMATIC1111/stable-diffusion-webui-wildcards.git", "d3964a790d13754d3f944c8407cd6ea4ebfb7982"),
}

for name, (url, commit) in REFS.items():
    path = ROOT / ".refs" / name
    if not path.exists():
        subprocess.run(["git", "clone", url, str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "-q", commit], check=True)
    print(f"{name}: {commit[:10]}")
