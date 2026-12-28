"""Portable replay adapter of the actual camera-plan and candidate joint-freeze commands."""
from pathlib import Path
import sys,json,hashlib
import inspect_source as S
from evaluate import camera
R=Path(__file__).resolve().parent
def main():
 src=Path(sys.argv[1]);j,b=S.read(src);p=json.load(open(R/'protocol.json'));rows=[]
 for x in [p['training'],*p['held']]:
  a=next(a for a in j['animations'] if a['name']==x['clip']);M=S.pose(j,b,a,x['time']);rows.append(dict(**x,**camera(M)))
 (R/'candidate'/'camera-plan.json').write_text(json.dumps(rows,indent=2))
 files=['protocol.json','inspect_source.py','section.py','teacher_blender.py','build_corrective.py','fit-interface-repair.json','diagnostic-export-receipt.json','prereg-fit.sha256','prereg-fit-final.sha256','prereg-diagnostic.sha256','evaluate.py','capture_native.py','candidate/training-private.npz','candidate/teacher-receipt.json','candidate/build-receipt.json','candidate/B-corrected.glb','candidate/camera-plan.json']
 p=json.load(open(R/'candidate'/'build-receipt.json'));assert not p['prefitSafetyGatePassed'] and p['rejectedDiagnostic'];assert not (R/'evaluation').exists()
 (R/'candidate'/'freeze.json').write_text(json.dumps(dict(scope='Exact rejected B proposal locked before held geometry, original guard negative; no retune. Camera plan based only on original source bone tracks.',candidateSHA256=p['candidateSHA256'],files={k:S.sha(R/k) for k in files}),indent=2))
if __name__=='__main__':main()
