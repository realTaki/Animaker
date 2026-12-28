import os
import sys,json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as gate
id=sys.argv[1]if len(sys.argv)>1 else'G1'
m=json.loads((P/f'dist/groom-{id}.json').read_text())['meshes']
head=json.loads(Path(os.environ['WILLOW_HEAD_MESH']).read_text())
def A(q):return np.asarray(q['P'],float),np.asarray(q['F'],int).reshape(-1,3)
def count(a,b):
 p,f=A(a);q,g=A(b);ta=p[f];tb=q[g]
 lo=np.maximum(ta.min((0,1)),tb.min((0,1)));hi=np.minimum(ta.max((0,1)),tb.max((0,1)))
 if (lo>hi).any():return np.empty((0,2),int)
 ia=np.where(((ta.max(1)>=lo)&(ta.min(1)<=hi)).all(1))[0];ib=np.where(((tb.max(1)>=lo)&(tb.min(1)<=hi)).all(1))[0]
 if not len(ia)or not len(ib):return np.empty((0,2),int)
 r=gate.cross_exact(p,f[ia],q,g[ib]);return np.c_[ia[r[:,0]],ib[r[:,1]]]
rows=[];cross=[];headcr=[]
for q in m:
 p,f=A(q);ta=p[f];area=np.linalg.norm(np.cross(ta[:,1]-ta[:,0],ta[:,2]-ta[:,0]),axis=1)/2;eu,c=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0,return_counts=True)
 self=gate.exact(p,f,np.ones(len(f),bool));centers=np.asarray([q['root']]+[(p[i*12+1+3]+p[i*12+1+9])/2 for i in range(q['rings'])]+[q['tip']]);t=np.diff(centers,axis=0);tn=np.linalg.norm(t,axis=1);a=np.arccos(np.clip(np.einsum('ij,ij->i',t[1:],t[:-1])/np.maximum(tn[1:]*tn[:-1],1e-12),-1,1))
 rows.append({'name':q['name'],'V':len(p),'T':len(f),'boundary':int((c==1).sum()),'nonmanifold':int((c>2).sum()),'degenerate':int((area<1e-12).sum()),'self_pairs':len(self),'longitudinal_center_tangent_p95_deg':float(np.percentile(a,95)*180/np.pi)})
 for b in head:
  r=count(q,b)
  if len(r):headcr.append({'hair':q['name'],'other':b['name'],'pairs':len(r),'above_y1p70':int((p[f[r[:,0]]].mean(1)[:,1]>1.70).sum())})
for i,a in enumerate(m):
 p,f=A(a)
 for j in range(i):
  b=m[j];r=count(a,b)
  if len(r):cross.append({'a':a['name'],'b':b['name'],'pairs':len(r),'above_y1p70':int((p[f[r[:,0]]].mean(1)[:,1]>1.70).sum())})
o={'meshes':rows,'hair_hair_pairs':cross,'hair_head_pairs':headcr,'summary':{'self':sum(x['self_pairs']for x in rows),'hair_hair':sum(x['pairs']for x in cross),'hair_hair_upper':sum(x['above_y1p70']for x in cross),'hair_head':sum(x['pairs']for x in headcr),'hair_head_upper':sum(x['above_y1p70']for x in headcr),'closed_meshes':sum(x['boundary']==0 and x['nonmanifold']==0 for x in rows)}}
(P/f'dist/geometry-audit-{id}.json').write_text(json.dumps(o,indent=2)+'\n');print(o['summary']);print('top self',sorted(rows,key=lambda x:x['self_pairs'],reverse=True)[:5]);print('top cross',sorted(cross,key=lambda x:x['pairs'],reverse=True)[:10]);print('head',sorted(headcr,key=lambda x:x['pairs'],reverse=True)[:10])
