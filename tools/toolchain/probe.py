#!/usr/bin/env python3
"""Read-only local toolchain probe. Run with the intended Animake Python and
optional ANIMAKE_BLENDER / ANIMAKE_THREE_LIVE executable overrides.

This prints the actually selected executable paths, versions, presence and
brief output; it installs nothing and performs no network requests.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def executable(command, override=None, args=("--version",), hash_binary=False):
    chosen = os.environ.get(override, command) if override else command
    target = shutil.which(chosen)
    if target is None:
        return {"selected": chosen, "status": "not executable"}
    try:
        result = subprocess.run([target, *args], capture_output=True, text=True,
                                timeout=15, check=False)
        first = next(iter((result.stdout + "\n" + result.stderr).strip().splitlines()), "")
        record = {"path": target, "status": "ok" if result.returncode == 0 else "error",
                  "exit": result.returncode, "output_first_line": first}
        if hash_binary:
            path = Path(target)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            record.update(bytes=path.stat().st_size, sha256=digest)
        return record
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"path": target, "status": type(exc).__name__, "message": str(exc)}

def package(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

def npm_package(name):
    file = ROOT / "node_modules" / name / "package.json"
    if not file.is_file():
        return None
    return json.loads(file.read_text())["version"]

def main():
    tools = {name: executable(name) for name in (
        "node", "npm", "python3", "uv", "git", "gh", "chromium",
        "gltf-transform", "gltf-validator")}
    for name in ("ffmpeg", "ffprobe"):
        tools[name] = executable(name, args=("-version",))
    tools["blender"] = executable("blender", override="ANIMAKE_BLENDER", hash_binary=True)
    # Official v2.0.1 standalone CLI does not expose --version. Its verified
    # release artifact SHA and help/command status identify the binary.
    tools["three-live-cli"] = executable("three-live-cli",
                                        override="ANIMAKE_THREE_LIVE",
                                        args=("--help",), hash_binary=True)
    deps = {p: package(p) for p in (
        "numpy", "scipy", "Pillow", "opencv-python", "opencv-python-headless",
        "nbformat", "nbclient", "ipykernel", "matplotlib", "vtk", "playwright",
        "onnxruntime", "mcp", "torch", "jax", "ai-edge-litert")}
    result = {
        "scope": "read-only selected local runtime; external historic study environments may differ",
        "architecture": platform.machine(), "platform": platform.platform(),
        "python": {"path": sys.executable, "version": platform.python_version()},
        "tools": tools, "python_packages": deps,
        "repo_node_packages": {p: npm_package(p) for p in (
            "three", "three-bvh-csg", "three-mesh-bvh", "esbuild")},
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
