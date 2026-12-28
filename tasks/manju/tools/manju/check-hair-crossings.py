"""Batch strict triangle-crossing checks on actual closed ribbon geometry.
Uses independently supplied generic QA gate. Deliberate hair-root/hair-layer
overlap is not treated as a defect; crossings within each closed solid and
in the visible critical face/head surface are separate metrics.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('head',type=Path);p.add_argument('gate',type=Path);p.add_argument('out',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
sys.path.insert(0,str(a.gate.parent));from strict_crossing_gate import exact
D=json.loads(a.input.read_text());H=json.loads(a.head.read_text())
tri=lambda fs:np.array([[f[0],f[i],f[i+1]] for f in fs for i in range(1,len(f)-1)],int)
r=[];allV=[];allF=[];ids=[];off=0;localFaces=[]
for i,(v,fs,name) in enumerate(zip(D['P'],D['F'],D['names'])):
 v=np.array(v,float);f=tri(fs);pairs=exact(v,f,np.ones(len(f),bool));r.append({'name':name,'triangles':len(f),'internalStrictCrossingPairs':len(pairs),'examples':pairs[:4].tolist()})
 if len(pairs):print(name,len(pairs),flush=True)
 # Critical front area only; actual other layer overlap near root and
 # posterior hair is intentionally not classified as a fault here.
 t=v[f];q=(t[:,:,1].max(1)>.24)&(t[:,:,1].min(1)<.68)&(t[:,:,2].max(1)>.17)&(abs(t[:,:,0]).min(1)<.40)
 if i>0 and q.any():allV.append(v);allF.append(f[q]+off);ids.extend([i]*int(q.sum()));localFaces.extend(np.flatnonzero(q).tolist());off+=len(v)
hv=np.array(H['vertices'],float);hf=tri(H['faces']);t=hv[hf];q=(t[:,:,1].max(1)>.24)&(t[:,:,1].min(1)<.68)&(t[:,:,2].max(1)>.15)
allV.append(hv);allF.append(hf[q]+off);ids.extend([-1]*int(q.sum()));localFaces.extend(np.flatnonzero(q).tolist());V=np.concatenate(allV);F=np.concatenate(allF);I=np.asarray(ids)
pair=exact(V,F,I>=0);pair=pair[(I[pair[:,0]]==-1)|(I[pair[:,1]]==-1)]
from collections import Counter
c=Counter(D['names'][I[i] if I[i]>=0 else I[j]] for i,j in pair)
contacts=[]
for i,j in pair:
 if I[i]<0:i,j=j,i
 part=int(I[i]);fidx=localFaces[i];Hidx=localFaces[j];v=V[F[i]];center=v.mean(0);h=V[F[j]];n=np.cross(h[1]-h[0],h[2]-h[0]);n/=max(np.linalg.norm(n),1e-12)
 if np.dot(n,center-np.array([0,.42,0]))<0:n=-n
 local=np.asarray(D['F'][part][fidx]);R=D['report'][part]['stations'];A=D['report'][part]['around'];stations=np.clip(local//max(1,A),0,R)
 contacts.append({'name':D['names'][part],'triangle':int(fidx),'head_triangle':int(Hidx),'center':center.tolist(),'normal':n.tolist(),'t':float(stations.mean()/max(1,R))})
result={'ribbons_with_self_crossings':[q for q in r if q['internalStrictCrossingPairs']],'total_internal_pairs':sum(q['internalStrictCrossingPairs'] for q in r),'visible_face_hair_crossings':len(pair),'parts':dict(c),'scope':'strict triangle interior tests, no shared-edge/vertex, coplanar and near-contact not included; region y .24-.68 and forward z; hair-layer/root overlaps outside face intentionally not a failure','records':r,'face_contacts':contacts}
a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ['records','face_contacts']},indent=2))

if a.check and (result['total_internal_pairs'] or result['visible_face_hair_crossings']):sys.exit(1)
