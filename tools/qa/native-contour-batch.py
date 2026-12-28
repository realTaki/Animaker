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

from PIL import Image


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def renderer_metadata(response, scene_name):
    """Keep official asset resolution distinct from the renderer's broad
    spatial/rig validation. RPC success alone can hide a missing model."""
    metadata = next((part.get("text") for part in response.get("content", [])
                     if part.get("type") == "text"), None)
    if metadata is None:
        raise ValueError(f"Missing renderer metadata for {scene_name}")
    meta = json.loads(metadata)
    asset_diagnostics = meta.get("assetDiagnostics", [])
    if asset_diagnostics:
        details = "; ".join(f"{d.get('code')}: {d.get('message')}" for d in asset_diagnostics)
        raise ValueError(f"Contour asset resolution failed for {scene_name}: {details}")
    return meta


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
                    return time.perf_counter() - started, reply.get("result", {})
                remaining = timeout - (time.perf_counter() - started)
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError(f"Three-Live {method} exceeded {timeout}s")
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError("Three-Live closed its local MCP output")
                buffer.extend(chunk)

        try:
            init, _ = rpc(1, "initialize", {
                "protocolVersion": "2024-11-05", "capabilities": {},
                "clientInfo": {"name": "animake-contour-batch", "version": "1"},
            })
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            for i, scene in enumerate(scenes):
                image = out / f"{scene.stem}.png"
                elapsed, response = rpc(i+2, "tools/call", {
                    "name": "three_live_render",
                    "arguments": {
                        "inputPath": str(scene), "outputPath": str(image),
                        "view": "camera", "width": width, "height": height,
                        "grid": False, "annotations": False,
                    },
                })
                meta = renderer_metadata(response, scene.name)
                with image.open("rb") as stream:
                    header = stream.read(24)
                if (header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                        or len(header) != 24
                        or struct.unpack(">II", header[16:24]) != (width, height)):
                    raise ValueError(f"Unexpected rendered PNG dimensions for {scene.name}")
                with Image.open(image) as rendered:
                    ranges = rendered.convert("RGBA").getextrema()
                uniform = all(lo == hi for lo, hi in ranges)
                if uniform:
                    raise ValueError(
                        f"Uniform contour image for {scene.name}; check asset-dir, scene asset ID and camera."
                    )
                rows.append({
                    "scene": scene.name, "sceneSha256": sha(scene),
                    "png": image.name, "pngSha256": sha(image), "seconds": elapsed,
                    "uniform": uniform, "rendererValid": meta.get("valid"),
                    "resolvedAssets": meta.get("resolvedAssets", []),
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
    p.add_argument("--cli", default=os.environ.get("ANIMAKE_THREE_LIVE", "three-live-cli"),
                   help="Official local CLI (default: ANIMAKE_THREE_LIVE or PATH)")
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--timeout", type=float, default=40)
    a = p.parse_args()
    cli = shutil.which(a.cli)
    if cli is None:
        p.error("Supply the official Three-Live CLI in ANIMAKE_THREE_LIVE or with --cli.")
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
