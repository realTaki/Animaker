"""Replay actual source inspection in temporary space and verify four report hashes."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_dir", type=Path, help="Directory containing the three exact external source assets")
    p.add_argument("--blender", default="blender", help="Blender executable (original 4.3.2)")
    a = p.parse_args()
    source = json.loads((HERE / "head-comparison-aggregate.json").read_text())["sources"]
    paths = {name: (a.source_dir / name).resolve(strict=True) for name in source}
    for name, path in paths.items():
        if sha(path) != source[name]["sha256"]:
            raise ValueError(f"Source identity mismatch: {name}")
    outputs = ("head-comparison-aggregate.json", "morph-contract-aggregate.json",
               "actual-open-heads-gray-wire.jpg", "actual-vroid-morph-contract.jpg")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="animaker-face-family-") as tmp:
        work = Path(tmp)
        for name, path in paths.items():
            (work / name).symlink_to(path)
        for name in ("extract_godette.py", "inspect_vrm.py", "study_heads.py", "inspect_morphs.py"):
            shutil.copy2(HERE / name, work / name)
        subprocess.run([a.blender, "--background", "--factory-startup", "--disable-autoexec",
                        "godette.blend", "--python-exit-code", "1", "--python", "extract_godette.py", "-t", "2"],
                       cwd=work, env=env, check=True)
        for script in ("study_heads.py", "inspect_morphs.py"):
            subprocess.run([sys.executable, "-B", script], cwd=work, env=env, check=True)
        failures = []
        for name in outputs:
            actual, expected = sha(work / name), sha(HERE / name)
            print(f"{name}: {'exact' if actual == expected else 'DIFFERS'} ({actual})")
            if actual != expected:
                failures.append(name)
        if failures:
            raise RuntimeError("Replay differs from the archived version: " + ", ".join(failures))

if __name__ == "__main__":
    main()
