"""Actual CC0 source inherited native face/optical/oral contacts vs adapted source topology.
All actual test conditions reproduce native weights only; no fitting."""
import sys,json,hashlib,collections,time
from pathlib import Path
import numpy as np
D=Path(__file__).parent;R=Path(sys.argv[1]);sys.path[:0]=[str(D/'donor_helpers'),str(R/'base/qa')]
from donor_probe import patch_assets,mesh_data,components
from strict_crossing_gate import exact,cross_exact
from posed_glb import PosedGLB
raw=patch_assets()[0]['PC_akane.fbx'];g=mesh_data(raw)['Body'];c=components(g['P'],g['F']);own=np.zeros(len(g['P']),int)-1
for i,q in enumerate(c):own[q['rawVIndices']]=i
ct=own[g['T'][:,0]];new=PosedGLB(D/'stage/pilot-round2.glb')
pairs={0:'Head · native CC0 shared skin carrier',2:'Ear.L · native shell',3:'Ear.R · native shell',5:'Oral · tongue/lower inner module',8:'Optic.L · sclera/upper lash carrier',9:'Optic.R · sclera/upper lash carrier',13:'Optic.L · blue iris',14:'Optic.R · blue iris',17:'Optic.L · original highlight',18:'Optic.R · original highlight',31:'Oral · upper inner module',52:'Nose · source detail'}
out=[]
for label,k,w in [('rest',None,0),('blink half','EYE_close',.5),('blink closed','EYE_close',1),('mouth half','A',.5),('mouth open','A',1)]:
 srcP=g['P'] if not k else g['P']+w*g['shapes'][k];morph={}if not k else{'Blink'if k=='EYE_close'else'MouthOpen':w}
 parts={p.name.rsplit('/',1)[0]:p for p in new.parts(morphs=morph)}
 def old(i):
  f=g['T'][ct==i];p,iv=np.unique(srcP,axis=0,return_inverse=True);return p.astype(float),iv.reshape(-1)[f]
 def cand(i):
  a=parts[pairs[i]];p,iv=np.unique(a.points.astype(np.float32),axis=0,return_inverse=True);return p.astype(float),iv.reshape(-1)[a.triangles]
 # Keep same triangle order and scope except actual export degenerate guard, disclose if any change in count.
 a,f=old(0);b,h=cand(0);assert len(f)==len(h)
 A=set(map(tuple,exact(a,f,np.ones(len(f),bool))));B=set(map(tuple,exact(b,h,np.ones(len(h),bool))))
 row={'condition':label,'sameNativeCarrierTriangleCount':len(f),'sourceStrictSelf':len(A),'adaptedStrictSelf':len(B),'exactInheritedIDs':len(A&B),'newIDs':len(B-A),'lostIDs':len(A-B),'firstNovel':sorted(B-A)[:8],'pairs':[]}
 for i in [5,8,9,13,14,17,18,31,52]:
  p,t=old(i);q,z=cand(i)
  ca=set(map(tuple,cross_exact(a,f,p,t)));cb=set(map(tuple,cross_exact(b,h,q,z)))
  row['pairs'].append({'i':i,'name':pairs[i],'sameTriangleCount':len(t)==len(z),'source':len(ca),'adapted':len(cb),'sameIDs':len(ca&cb)if len(t)==len(z)else None,'newIDs':len(cb-ca)if len(t)==len(z)else None})
 out.append(row);print(label,row['sourceStrictSelf'],row['adaptedStrictSelf'],row['exactInheritedIDs'],row['newIDs'],[(x['i'],x['source'],x['adapted'],x['newIDs'])for x in row['pairs']],flush=True)
(D/'stage/donor-contact-receipt.json').write_text(json.dumps({'nativeSourceSHA':hashlib.sha256(raw).hexdigest(),'candidateSHA':hashlib.sha256((D/'stage/pilot-round2.glb').read_bytes()).hexdigest(),'sourceScope':'same native semantic triangle IDs; physical native geometry only; excludes new brow/neck domains','rows':out},indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
