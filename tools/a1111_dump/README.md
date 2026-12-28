# Parity dump

Saves every stage of a set of A1111 runs, so that they can be compared with this engine.

## 1. Make the dumps in A1111

A1111 must use Torch 2.7.0 and SDP attention. `run_a1111.cmd` starts an existing install that way.
It downloads Torch once (about 3 GB) into the work folder.

```
tools\a1111_dump\run_a1111.cmd E:\stable-diffusion-webui E:\kyoko-parity
```

In the browser:

1. Select an SDXL checkpoint.
2. txt2img: enter a prompt and a negative prompt, 1024x1024, 20 steps, a fixed seed.
3. Script: `Kyoko parity dump`. Enter a LoRA tag, for example `<lora:name:0.8>`.
4. Generate. 20 seeds with a LoRA make 80 images.

Do this once with an eps checkpoint and once with a v-prediction checkpoint.

To use another A1111 install, copy this folder into its `extensions` folder.

## 2. Compare

```
.venv\Scripts\python -m tools.compare_dumps E:\kyoko-parity\outputs\kyoko_dump\<time> --ckpt-dir E:\stable-diffusion-webui\models\Stable-diffusion --lora-dir E:\stable-diffusion-webui\models\Lora
```

It runs the same requests here and prints the first stage that differs for each. `report.html` in `--out` shows the images side by side.
