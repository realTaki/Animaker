"""Frozen source-driven transition specification, no candidate metrics."""
from pathlib import Path
import json
import numpy as np
D=Path(__file__).resolve().parent;q=json.loads((D/'source-phase-map-corrected.json').read_text())
DURATION=float(np.float32(.2));KEYS=np.linspace(0,DURATION,25).astype('<f4');WALK=q['actual_source_clips']['Walk_Loop']['actual_native_duration_s'];RUN=q['actual_source_clips']['Run_Loop']['actual_native_duration_s'];starts=np.asarray([7.5,23.5,39.5,55.5])/64
WA=np.asarray(q['phase_map']['walk_unwrapped_phases']);RA=np.asarray(q['phase_map']['run_unwrapped_phases'])
def run_phase(arm,p):
 if arm=='A':return float(p)
 u=float(p);u=u if u>=WA[0]else u+1
 return float(np.interp(u,WA,RA)%1.)
def source_times(arm,i,elapsed):
 p=starts[i];r=run_phase(arm,p);return float(((p*WALK+elapsed)%WALK)),float(((r*RUN+elapsed)%RUN))
def smooth(t):
 u=float(np.clip(t/DURATION,0,1));return u*u*(3-2*u)
def clipname(i):return f'e63_walk_run_{i}'
