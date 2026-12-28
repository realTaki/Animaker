#!/usr/bin/env python3
"""Replay either historical actual-camera study with externally prepared source inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RECEIPTS = HERE / "receipts"


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root, expected):
    for name, digest in expected.items():
        p = root / name
        if not p.is_file() or sha(p) != digest:
            raise ValueError(f"Missing or mismatching prepared source input: {name}")
    return len(expected)


def compare(actual, expected, name="summary"):
    """The recorded scientific metrics are invariant; report small numeric variation."""
    if expected is None or isinstance(expected, (bool, str)):
        if actual != expected:
            raise ValueError(f"Outcome differs at {name}")
    elif isinstance(expected, (int, float)):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isclose(actual, expected, abs_tol=1e-7, rel_tol=1e-7):
            raise ValueError(f"Recorded numerical result differs at {name}: {actual} vs {expected}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"Recorded list differs at {name}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{name}/{i}")
    elif isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"Missing results at {name}")
        for k, b in expected.items():
            if k not in actual:
                raise ValueError(f"Missing result {name}/{k}")
            compare(actual[k], b, f"{name}/{k}")
    else:
        raise TypeError(name)


def run(study, inputs, output, generated):
    identity = load(RECEIPTS / "external-input-identities.json")
    archived = load(RECEIPTS / "aggregate-results.json")[study]
    count = verify_files(inputs, identity[study])
    if study == "lumine":
        name, expected = next(iter(identity["generated"].items()))
        verify_files(generated, {Path(name).name: expected})
    if output.exists() or output == REPO or REPO in output.parents:
        raise ValueError("Choose a new work directory outside the repository")
    output.mkdir(mode=0o700, parents=True)
    for f in (HERE / "code" / study).glob("*.py"):
        shutil.copyfile(f, output / f.name)
    env = os.environ.copy()
    env.update(ANIMAKER_Q1_INPUT_DIR=str(inputs), ANIMAKER_Q1_GENERATED_DIR=str(generated),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def call(filename):
        subprocess.run([sys.executable, str(output / filename)], cwd=output, env=env, check=True)
    if study == "pilot":
        shutil.copyfile(RECEIPTS / "pilot-protocol.json", output / "protocol.json")
        for filename in ("track.py", "camera_fit.py", "closure_check.py", "outline_check.py"):
            call(filename)
        a = load(output / "actual-calibration-receipt.json")
        compare({"trainCount":len(a["train"]),"heldCount":len(a["held"]),
                 "selectedMarkerCount":a["selectedMarkerCount"],"cameraMarkerCount":a["cameraMarkerCount"],
                 "neverCameraFit":a["neverCameraFit"],"models":{k:v["summary"] for k,v in a["models"].items()}},
                {k:archived[k] for k in ("trainCount","heldCount","selectedMarkerCount","cameraMarkerCount","neverCameraFit","models")})
        compare(load(output / "outline-only-independent-receipt.json")["scores"], archived["outline"], "silhouette")
        compare(load(output / "closure-direct-receipt.json"), archived["closure"], "closure")
    else:
        shutil.copyfile(RECEIPTS / "lumine-preregister.json", output / "preregister.json")
        call("observe.py")
        # Freeze the newly replayed library before running its validation/held
        # evaluator. The earlier rejected detector and original freeze are historical.
        old = RECEIPTS / "lumine-pre-held-observation-freeze.json"
        freeze = {f:sha(output/f) for f in ("preregister.json", "observe.py", "library-observations.json",
                                            "actual-library-feature-audit.jpg")}
        freeze["historicalPreHeldFreezeSHA256"] = sha(old)
        (output/"pre-held-observation-freeze.json").write_text(json.dumps(freeze,indent=2)+"\n")
        call("calibrate.py")
        a = load(output / "actual-and-generated-camera-receipt.json")
        compare(a["actualHeldFullGate"], archived["heldGatePassed"], "known camera gate")
        compare(a["actualSummary"], archived["knownCameraSummary"], "known camera metrics")
        for expected in archived["generated"]:
            compare(a["generatedResults"][str(expected["panel"])],
                    {k:v for k,v in expected.items() if k!="panel"}, "generated panel")
        call("board_only.py")
    print(f"Verified {count} original prepared source identities; all recorded metrics/visibility/gate checks match within numerical tolerance.")
    print("Actual replay outputs (private):", output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",choices=["pilot","lumine"],default="pilot")
    p.add_argument("--input-dir",type=Path,help="Exact prepared external image, camera and observation directory")
    p.add_argument("--generated-dir",type=Path,default=REPO/"references/hjt/generated")
    p.add_argument("--workdir",type=Path,help="New directory outside repository")
    p.add_argument("--stored-results",action="store_true",help="Inspect independently measured archived aggregate; no replay")
    args=p.parse_args()
    if args.stored_results:
        print(json.dumps(load(RECEIPTS/"aggregate-results.json")[args.study],indent=2))
        return
    if args.input_dir is None or args.workdir is None:
        p.error("--input-dir and --workdir are required for an actual replay")
    run(args.study,args.input_dir.resolve(),args.workdir.resolve(),args.generated_dir.resolve())


if __name__=="__main__":
    main()
