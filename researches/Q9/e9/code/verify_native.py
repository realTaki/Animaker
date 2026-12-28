"""Actual stock native readback compared to frozen raw ordinary GLB and exact original unrelated torso."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from prepare import import_module,sha
from export_native import read_unchecked
R=Path(__file__).resolve().parent;O=R/'evaluation';N=O/'native'
def conv(P):return P[:,[0,2,1]]*np.array([1,1,-1])
def load(p):return json.load(open(p))
def main():
 S=import_module('native_helper',Path(sys.argv[2]));j,b=S.read(Path(sys.argv[1]));D=np.load(R/'source'/'hand-private.npz');data=load(R/'prospective-plan.json');native=load(R/'candidate'/'native-receipt.json');A,F,p=S.geom(j,b,190);vr=np.ones(len(A['POSITION']),bool);vr[D['rawIDs']]=False;idx=np.flatnonzero(vr);ids={'source':D['rawIDs'],'A':np.arange(len(idx),native['A']['actualFullTorsoV']),'B':np.arange(len(idx),native['B']['actualFullTorsoV'])}
 rows={};actual={}
 for arm in ('source','A','B'):
  rec=load(N/f'{arm}-receipt.json');assert len(rec['poses'])==5 and all(sha(N/x['file'])==x['sha256'] for r in rec['poses'] for x in r['renders']);assert sum(len(x['renders']) for x in rec['poses'])==7
  g,b0=(j,b) if arm=='source' else read_unchecked(R/'candidate'/f'{arm}-native.glb')
  A0,F0,p0=S.geom(g,b0,190);Z=np.load(N/f'{arm}-readback-private.npz');rows[arm]={};actual[arm]={}
  for r in [dict(clip='bind',timeSeconds=0),*data['actualHeldPoses']]:
   c=r['clip'];P=conv(Z[f'{c}_P']);I=Z[f'{c}_I'];assert np.array_equal(I,F0)
   if c=='bind':Q=A0['POSITION'].astype(float)
   else:M=S.pose(j,b,next(a for a in j['animations'] if a['name']==c),r['timeSeconds']);Q,_=S.deform(g,b0,M,190,A0)
   e=np.linalg.norm(P-Q,axis=1);rr=dict(actualHandRawNativeMaxMm=float(e[ids[arm]].max()*1000),actualWholeTorsoRawNativeMaxMm=float(e.max()*1000),actualNativeIndicesExact=True,actualRenderV=len(P),actualT=len(I))
   if arm=='source':actual[arm][c]=P[idx].copy()
   else:rr['unrelatedNativeMaxMm']=float(np.max(np.linalg.norm(actual['source'][c]-P[:len(idx)],axis=1))*1000)
   rows[arm][c]=rr
 gate=all(v['actualHandRawNativeMaxMm']<=.2 and v.get('unrelatedNativeMaxMm',0)<.002 for ar in rows.values()for v in ar.values())
 out=dict(scope='Actual standard stock Blender5.2.6 evaluated original native GLB positions and index arrays, original unaffected torso rows matched by exact source index remapping.',candidateFreezeSHA256=sha(R/'candidate'/'freeze.json'),nativeReceipts={a:sha(N/f'{a}-receipt.json')for a in rows},nativeReadbackPrivateHashes={a:sha(N/f'{a}-readback-private.npz')for a in rows},rows=rows,actualNativeGate=bool(gate))
 (O/'native-readback.json').write_text(json.dumps(out,indent=2));print('NATIVE',gate,max(v['actualHandRawNativeMaxMm'] for a in rows.values()for v in a.values()),max(v.get('unrelatedNativeMaxMm',0)for a in rows.values()for v in a.values()))
if __name__=='__main__':main()
