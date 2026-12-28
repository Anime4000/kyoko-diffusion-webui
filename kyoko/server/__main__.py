"""python -m kyoko.server --ckpt-dir path/to/Stable-diffusion --lora-dir path/to/Lora"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kyoko.server", description="HTTP API with the addresses of A1111.")
    p.add_argument("--ckpt-dir", type=Path, help="folder with SDXL checkpoints")
    p.add_argument("--ckpt", type=Path, help="load this checkpoint first")
    p.add_argument("--lora-dir", type=Path)
    p.add_argument("--embeddings-dir", type=Path)
    p.add_argument("--upscaler-dir", type=Path, action="append", default=[], help="folder with ESRGAN models. Can be given more than once.")
    p.add_argument("--wildcards-dir", type=Path, help="name.txt gives a random line for __name__ in a prompt")
    p.add_argument("--out", type=Path, default=Path("outputs"), help="saved images, hashes.json and config.json")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens the server to the network. There is no password.")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--autolaunch", action="store_true", help="open the page in the browser when the server is ready")
    p.add_argument("--device", default="cuda")
    return p


def port_problem(host: str, port: int) -> str | None:
    """Found out before the checkpoint is loaded."""
    try:
        with socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET):
            return None
    except OSError as error:
        return f"port {port} on {host} cannot be used ({error.strerror}). Another program may use it, for example A1111. Choose another one with --port."


def open_page(server, address: str):
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.1)
    webbrowser.open(address)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.ckpt and not args.ckpt_dir:
        parser.error("--ckpt-dir or --ckpt is required")
    if problem := port_problem(args.host, args.port):
        print(f"Error: {problem}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    import uvicorn

    from kyoko.engine.checkpoint import CheckpointError
    from kyoko.engine.lora import LoraLibrary
    from kyoko.engine.upscale import UpscalerLibrary
    from kyoko.server.app import LOCAL, create_app
    from kyoko.server.checkpoints import CheckpointList
    from kyoko.server.options import Options
    from kyoko.server.service import RequestError, Service

    try:
        checkpoints = CheckpointList(args.ckpt_dir, args.out / "hashes.json")
        options = Options(args.out / "config.json")
        if args.ckpt:
            options.data["sd_model_checkpoint"] = checkpoints.add(args.ckpt).name
        service = Service(checkpoints, LoraLibrary(args.lora_dir) if args.lora_dir else None, options, args.out,
                          args.embeddings_dir, args.device, args.wildcards_dir, UpscalerLibrary(args.upscaler_dir, args.device))
        service.load_selected()
    except (CheckpointError, RequestError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    if args.host not in LOCAL:
        logging.warning("The server is open to the network and has no password")
    server = uvicorn.Server(uvicorn.Config(create_app(service, args.host in LOCAL), host=args.host, port=args.port))
    if args.autolaunch:
        host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else f"[{args.host}]" if ":" in args.host else args.host
        threading.Thread(target=open_page, args=(server, f"http://{host}:{args.port}/"), daemon=True).start()
    try:
        server.run()
    except KeyboardInterrupt:  # Ctrl+C
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
