"""Diagnostic only: exact previously failed preflight .030mm keys, no optimization."""
from pathlib import Path
import sys,time,json,hashlib,numpy as np
from gap_control import direction_basis
D=Path(__file__).resolve().parent;R=D.parent
canon=Path(sys.argv[1]);start=time.perf_counter();z,ids,n,s=direction_basis(canon)
pre=json.load(open(D/'physical-feasibility.json'));assert not pre['qualified']and pre['amplitude_mm']==.03
assert pre['gates']['positive_active_full_faces'] and not pre['gates']['body_anchor_gap']
C=np.load(R/'C-followup/private/C-keys.npz')['keys'];keys=C.copy();keys[1]+=.03/1000*s[:,None]*n
assert np.array_equal(keys[0],C[0])
off=np.setdiff1d(np.arange(len(s)),z['region']);assert np.array_equal(keys[:,off],C[:,off])and np.array_equal(keys[:,z['rim']],C[:,z['rim']])
(D/'private').mkdir(mode=0o700,exist_ok=False);np.savez_compressed(D/'private/D-keys.npz',keys=keys)
r={'original_preflight_qualified':False,'status':'unpromoted exact diagnostic candidate','fixed_amplitude_mm':.03,'elapsed_s':time.perf_counter()-start,'actual_changed_raw_morph_rows':int(np.any(keys[1]!=C[1],axis=1).sum()),'max_actual_delta_mm':float(np.linalg.norm(keys-C,axis=2).max()*1000),'unchanged_raw_rows':len(off),'exact_original_chest_key':True,'exact_opening_rows':len(z['rim']),'keys_sha256':hashlib.sha256((D/'private/D-keys.npz').read_bytes()).hexdigest()}
(D/'generate-d-receipt.json').write_text(json.dumps(r,indent=2)+'\n')
