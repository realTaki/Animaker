"""Run the recorded experiment with external, exact private inputs and fresh output."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["fit","freeze","evaluate"])
    ap.add_argument("--config",required=True,type=Path)
    ap.add_argument("--output-dir",required=True,type=Path)
    a=ap.parse_args()
    config=a.config.resolve();out=a.output_dir.resolve()
    # Never alter the immutable cached data in the source directory.
    if out==HERE or HERE in out.parents: ap.error("Choose an external output directory")
    env=dict(os.environ,ANIMAKER_CONFIDENCE_CONFIG=str(config),ANIMAKER_CONFIDENCE_RUN=str(out),
             OPENBLAS_NUM_THREADS="1")
    if a.stage=="fit":
        out.mkdir(parents=True,exist_ok=False)
        (out/"candidates").mkdir();(out/"evaluation").mkdir()
        subprocess.run([sys.executable,"-B",str(HERE/"fit.py")],env=env,check=True)
    elif a.stage=="freeze":
        if list((out/"evaluation").iterdir()):raise ValueError("Evaluation already exists")
        fit=json.loads((out/"candidates/fit-receipt.json").read_text())
        files=sorted((out/"candidates").glob("*"))
        expected={"fit-receipt.json"}
        for name,r in fit.items():
            for arm,v in r["arms"].items():
                filename=f"{name}-{arm}.npz";expected.add(filename)
                if sha(out/"candidates"/filename)!=v["candidate_sha256"]:raise ValueError("Candidate hash mismatch")
        if {p.name for p in files}!=expected:raise ValueError("Unexpected candidate files")
        if len(expected)!=17:raise ValueError("Expected complete two-case, 16-arm fit")
        manifest={"utc":datetime.now(timezone.utc).isoformat(),"held_evaluation_empty":True,
                  "config_sha256":sha(config),"files":{str(p.relative_to(out)):sha(p) for p in files},
                  "source":{p.name:sha(p) for p in HERE.glob("*.py")}}
        with (out/"candidate-freeze.json").open("x") as f:json.dump(manifest,f,indent=1)
    else:
        freeze=json.loads((out/"candidate-freeze.json").read_text())
        if freeze["config_sha256"]!=sha(config):raise ValueError("Config changed after freeze")
        if any(sha(HERE/k)!=v for k,v in freeze["source"].items()):raise ValueError("Source changed after freeze")
        if list((out/"evaluation").iterdir()):raise ValueError("Evaluation already exists")
        subprocess.run([sys.executable,"-B",str(HERE/"evaluate.py")],env=env,check=True)
if __name__=="__main__":main()
