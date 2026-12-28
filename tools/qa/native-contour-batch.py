"""Render a trusted static camera-scene roster in one local official Three-Live MCP process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import struct
import subprocess
import time


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def render_batch(exe, assets, scenes, out, width, height, timeout):
    start = time.perf_counter()
    rows = []
    with (out / "renderer.stderr").open("wb") as log:
        proc = subprocess.Popen(
            [str(exe), "--engine", "node", "--asset-dir", str(assets), "mcp"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0,
        )
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        buffer = bytearray()

        def send(message):
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            proc.stdin.flush()

        def rpc(identifier, method, params):
            started = time.perf_counter()
            send({"jsonrpc": "2.0", "id": identifier, "method": method, "params": params})
            while True:
                while b"\n" in buffer:
                    end = buffer.index(b"\n")
                    line = bytes(buffer[:end])
                    del buffer[:end + 1]
                    reply = json.loads(line)
                    if "id" not in reply:
                        continue
                    if reply["id"] != identifier:
                        raise RuntimeError(f"Unexpected Three-Live response ID: {reply['id']}")
                    if reply.get("error") or reply.get("result", {}).get("isError"):
                        raise RuntimeError(f"Three-Live {method} failed: {str(reply)[:1200]}")
                    return time.perf_counter() - started
                remaining = timeout - (time.perf_counter() - started)
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError(f"Three-Live {method} exceeded {timeout}s")
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("Three-Live closed its local MCP output")
                buffer.extend(chunk)

        try:
            init = rpc(1, "initialize", {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "animake-contour-batch", "version": "1"},
            })
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            for i, scene in enumerate(scenes):
                image = out / f"{scene.stem}.png"
                elapsed = rpc(i+2, "tools/call", {
                    "name": "three_live_render",
                    "arguments": {
                        "inputPath": str(scene), "outputPath": str(image),
                        "view": "camera", "width": width, "height": height,
                        "grid": False, "annotations": False,
                    },
                })
                with image.open("rb") as stream:
                    header = stream.read(24)
                if (header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                        or len(header) != 24
                        or struct.unpack(">II", header[16:24]) != (width, height)):
                    raise ValueError(f"Unexpected rendered PNG dimensions for {scene.name}")
                rows.append({
                    "scene": scene.name, "sceneSha256": sha(scene),
                    "png": image.name, "pngSha256": sha(image), "seconds": elapsed,
                })
        finally:
            selector.close()
            proc.stdin.close()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return {
        "engine": "Three-Live / persistent Node MCP", "cliSha256": sha(exe),
        "width": width, "height": height, "initializeSeconds": init,
        "totalSeconds": time.perf_counter() - start, "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+", type=Path, help="Local trusted camera scene JS files, each using the same approved asset directory.")
    p.add_argument("--asset-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="A fresh output directory.")
    p.add_argument("--cli", default="three-live-cli")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--timeout", type=float, default=40)
    a = p.parse_args()
    cli = shutil.which(a.cli)
    if cli is None:
        p.error("Supply the local official Three-Live release with --cli.")
    scenes = [s.resolve(strict=True) for s in a.scenes]
    if any(s.suffix != ".js" or not s.is_file() for s in scenes) or len({s.stem for s in scenes}) != len(scenes):
        p.error("Provide readable JS scenes with unique filenames.")
    assets = a.asset_dir.resolve(strict=True)
    if not assets.is_dir() or not (0 < a.width <= 4096 and 0 < a.height <= 4096 and 0 < a.timeout <= 300):
        p.error("Choose an asset directory, positive dimensions up to 4096 and a timeout up to 300s.")
    out = a.out.resolve()
    if out == assets or assets in out.parents:
        p.error("Choose an output directory separate from the input asset directory.")
    out.mkdir(parents=True, exist_ok=False)
    receipt = render_batch(Path(cli).resolve(), assets, scenes, out, a.width, a.height, a.timeout)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"{len(receipt['rows'])} camera views in {receipt['totalSeconds']:.3f}s; {out / 'receipt.json'}")


if __name__ == "__main__":
    main()
