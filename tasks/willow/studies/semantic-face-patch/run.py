"""Run the original continuous Willow study in a fresh output directory."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-crops", type=Path, help="Exact six historical registered crops")
    source.add_argument("--video", type=Path, help="Authorized original silent turntable for fresh registration")
    p.add_argument("--out", required=True, type=Path, help="New private/replay output directory")
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists():
        raise ValueError("Choose a fresh output directory")
    if HERE == out or HERE in out.parents:
        raise ValueError("Choose an output directory outside the checked-in study source")
    for name, item in json.loads((HERE / "source-lineage.json").read_text())["files"].items():
        if sha(HERE / name) != item["current_sha256"]:
            raise RuntimeError(f"Source lineage mismatch: {name}")
    env = dict(os.environ, ANIMAKE_WILLOW_STUDY_DIR=str(out),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def call(*args):
        subprocess.run([str(x) for x in args], cwd=ROOT, env=env, check=True)

    def script(name, *args):
        call(sys.executable, HERE / name, *args)

    def bundle(name):
        destination = out / (name + ".mjs")
        call(ROOT / "node_modules/.bin/esbuild", HERE / (name + ".ts"),
             "--bundle", "--platform=node", "--format=esm", f"--outfile={destination}")
        return destination

    script("prepare-continuous-source.py", "--out", out,
           "--source-crops" if a.source_crops else "--video",
           (a.source_crops or a.video).resolve())
    script("base-source-observations.py")
    base = bundle("continuous-base-export")
    for suffix, options in (("continuous-base", ()),
                            ("continuous-base-macro", ("--macro",)),
                            ("continuous-base-local-c1", ("--fair",))):
        script("continuous-base.py", *options)
        call("node", base, out, suffix)
    script("continuous-eye-extraction.py")
    call("node", bundle("continuous-eye-export"), out)
    script("continuous-eye-optics.py")
    optics = bundle("continuous-optics-export")
    call("node", optics, out, "continuous-eye-optics")
    script("continuous-optics-texture.py", out, "continuous-eye-optics")
    script("continuous-face-features.py")
    call("node", optics, out, "continuous-face-features")
    script("continuous-optics-texture.py", out, "continuous-face-features")
    expected = json.loads((HERE / "actual-receipt.json").read_text())["glb_sha256"]
    actual = {stem: sha(out / (stem + ".glb")) for stem in expected}
    exact = {stem: actual[stem] == expected[stem] for stem in expected}
    mode = json.loads((out / "continuous-source-input-receipt.json").read_text())["mode"]
    (out / "replay-summary.json").write_text(json.dumps(
        {"input_mode": mode, "glb_sha256": actual, "matches_historical": exact}, indent=2) + "\n")
    print(f"{mode}: {sum(exact.values())}/{len(exact)} historical GLB hashes match")
    if a.source_crops and not all(exact.values()):
        raise RuntimeError("Exact historical input replay differs; inspect actual generated reports")

if __name__ == "__main__":
    main()
