"""Exact final skull section support used for disjoint individually closed root leaves.
Only the newly fitted generic bare-film head is used; no prior model geometry."""
from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parents[1];sys.path.insert(0,str(D/'base/qa'));from mesh_report import read_glb
p,f=read_glb(D/'output/head/head.glb')['head/0'];p=p*.26+[0,1.70,0]
edge=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0);rows=[]
for y in np.arange(1.52,1.700,.002):
 a,b=edge.T;hit=(np.minimum(p[a,1],p[b,1])<=y)&(np.maximum(p[a,1],p[b,1])>y);a,b=a[hit],b[hit];t=(y-p[a,1])/(p[b,1]-p[a,1]);q=p[a]+t[:,None]*(p[b]-p[a])
 if not len(q):continue
 c=(q.min(0)+q.max(0))*.5;a=np.arctan2(q[:,0]-c[0],q[:,2]-c[2]);r=np.linalg.norm((q-c)[:,[0,2]],axis=1);o=np.argsort(a);a=a[o];r=r[o];a=np.r_[a[-1]-2*np.pi,a,a[0]+2*np.pi];r=np.r_[r[-1],r,r[0]]
 rows.append({'y':float(y),'center':[float(c[0]),float(c[2])],'r':np.interp(np.linspace(-np.pi,np.pi,145),a,r).tolist()})
rows.append({'y':1.70007,'center':[0,float(rows[-1]['center'][1])],'r':[.0009]*145})
(D/'output/new-skull-section-support.json').write_text(json.dumps(rows,separators=(',',':')))
