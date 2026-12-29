"""Descriptive post-gate actual curvature and strongest triangle witnesses; not another fit."""
import json,sys
from pathlib import Path
import numpy as np
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
A=PosedGLB(D/'candidate.glb');base={p.name:p for p in A.parts()};mp=json.loads((D/'private-native-rings.json').read_text());ss={n:p for _,_,n,p in A.surfaces()}
def norm(p,f):
 t=p[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);return n/np.linalg.norm(n,axis=1)[:,None]
def face_edges(p,ids):
 N=norm(p.points,p.triangles);H=np.asarray(p.points,np.float32);key={tuple(H[i])for i in ids};d={}
 for j,f in enumerate(p.triangles):
  for u,v in zip(f,np.roll(f,-1)):
   a,b=tuple(H[u]),tuple(H[v])
   if a in key and b in key and a!=b:d.setdefault(tuple(sorted((a,b))),[]).append(N[j])
 return d
def ang(x,y):return float(np.degrees(np.arccos(np.clip(x@y,-1,1))))
rows=[]
for w in (0,.5,1):
 ps={p.name:p for p in A.parts(morphs={'Blink':w})};d={'weight':w,'eyes':{},'facets':{}}
 for n in ('head/0','eye.R/0','eye.L/0'):
  a=base[n];b=ps[n];F=a.triangles;delta=A.array(ss[n]['targets'][0]['POSITION']);mask=np.any(np.any(delta!=0,axis=1)[F],axis=1);dot=np.sum(norm(a.points,F)*norm(b.points,F),axis=1);value=np.degrees(np.arccos(np.clip(dot,-1,1)));ix=int(np.argmax(value));d['facets'][n]={'possible_moved_faces':int(mask.sum()),'relative_facet_change_p95_deg':float(np.percentile(value[mask],95)),'relative_worst_face_index':ix,'relative_worst_face_angle_deg':float(value[ix])}
 for s in ('R','L'):
  h=ps['head/0'];q=ps[f'eye.{s}/0'];m=mp[s];H=face_edges(h,m['skin_raw_ids']);E=face_edges(q,m['eye_raw_rows']['6']);Z=face_edges(q,m['eye_raw_rows']['5']);assert len(H)==len(E)==len(Z)==36 and set(H)==set(E) and all(len(x)==1 for x in H.values())and all(len(x)==1 for x in E.values())and all(len(x)==2 for x in Z.values())
  d['eyes'][s]={'actual_skin_optic_cross_seam_p50_p95_max_deg':np.percentile([ang(H[k][0],E[k][0])for k in H],[50,95,100]).tolist(),'actual_R5_internal_p50_p95_max_deg':np.percentile([ang(*x)for x in Z.values()],[50,95,100]).tolist()}
 rows.append(d)
out={'scope':'Same actual candidate native pose, descriptive post-gate physical turn; preserved partial candidate, no objective changes or extra variant. Strong upper optical face local normal turn limits visual quality; not full closure.','rows':rows}
(D/'physical-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
