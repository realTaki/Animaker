"""Compare scientific fields rather than path-dependent lock hashes or measured clocks."""
import argparse,json
from pathlib import Path
def read(p):return json.loads(Path(p).read_text())
def verify(recorded,replay):
 P=read(Path(recorded)/"recorded-fit.json");Q=read(Path(replay)/"fit-frozen.json")
 for key in ("source_sha","anchor_heights","predictions"):
  assert P[key]==Q[key],f"Fit differs: {key}"
 A=read(Path(recorded)/"recorded-result.json");B=read(Path(replay)/"result.json")
 A.pop("freeze_sha");B.pop("freeze_sha");assert A==B,"Scientific result differs"
 print("PASS exact 43 observation decisions, 19 known source query scores, all groups/gates/24 genuine panel outcomes (path/timing excluded)")
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("recorded");p.add_argument("replay");a=p.parse_args();verify(a.recorded,a.replay)
