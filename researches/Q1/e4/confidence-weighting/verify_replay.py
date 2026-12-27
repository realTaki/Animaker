"""Verify the actual clean replay against the immutable numerical archive."""
from pathlib import Path
import argparse, hashlib, json
HERE=Path(__file__).resolve().parent

def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items() if k not in
                ("elapsed_sec","fit_sec","evaluation_sec","source_raster_sha256")}
    if isinstance(obj,list):return [clean(x) for x in obj]
    return obj

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output_dir",type=Path);a=p.parse_args()
    baseline=json.loads((HERE/"recorded-fit-receipt.json").read_text())
    actual=json.loads((a.output_dir/"candidates/fit-receipt.json").read_text())
    if clean(baseline)!=clean(actual):raise ValueError("Fit receipts differ")
    count=0
    for case,r in baseline.items():
        for arm,v in r["arms"].items():
            if sha(a.output_dir/"candidates"/f"{case}-{arm}.npz")!=v["candidate_sha256"]:
                raise ValueError("Candidate file differs")
            count+=1
    a0=json.loads((HERE/"recorded-result.json").read_text())
    a1=json.loads((a.output_dir/"evaluation/result.json").read_text())
    if clean(a0)!=clean(a1):raise ValueError("Held metrics differ")
    print(f"{count} candidate archives byte-exact; all numerical training and held results exact.")
if __name__=="__main__":main()
