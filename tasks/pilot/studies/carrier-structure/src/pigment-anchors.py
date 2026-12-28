import numpy as np,importlib.util,json
from pathlib import Path
spec=importlib.util.spec_from_file_location('glb','pilot-glb.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);A=mod.Asset('study/baseline.glb')
p=A.arr(212).astype(float);I=A.arr(223).reshape(-1,3)
tri=p[I];a=tri[:,0,:2];u=tri[:,1,:2]-a;v=tri[:,2,:2]-a;det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
names=['Neutral_brow_1','Neutral_brow_2','Fine_raised_lid_crease','Fine_raised_lid_crease_1']
out={}
for name in names:
 i,n=A.nodes[name];attrs=A.J['meshes'][n['mesh']]['primitives'][0]['attributes'];P=A.arr(attrs['POSITION']).astype(float);N=A.arr(attrs['NORMAL']);world,_=A.world_mesh(name)
 m=np.linalg.lstsq(np.c_[P,np.ones(len(P))],world,rcond=None)[0]
 print(name,'rest world affine',np.max(abs(np.c_[P,np.ones(len(P))]@m-world)),np.round(m,6))
 out[name]=[]
 for k,q in enumerate(P):
  w=q[:2]-a;s=np.divide(w[:,0]*v[:,1]-w[:,1]*v[:,0],det,out=np.zeros(len(det)),where=abs(det)>1e-14);t=np.divide(u[:,0]*w[:,1]-u[:,1]*w[:,0],det,out=np.zeros(len(det)),where=abs(det)>1e-14)
  mask=(det>1e-14)&(s>=-1e-7)&(t>=-1e-7)&(s+t<=1+1e-7)
  zz=tri[:,0,2]+s*(tri[:,1,2]-tri[:,0,2])+t*(tri[:,2,2]-tri[:,0,2])
  ids=np.flatnonzero(mask)
  if not len(ids):out[name].append(None);continue
  # use the nearest outward front face in z rather than snapping onto a hidden proxy chart.
  j=ids[np.argmin(abs(zz[ids]-q[2]))]
  out[name].append(dict(face=int(j),barycentric=[float(1-s[j]-t[j]),float(s[j]),float(t[j])],offsetZ=float(q[2]-zz[j])))
 d=np.array([v['offsetZ']*1000 for v in out[name]if v])
 print('anchors',len(d),len(P),'offsetMM',np.quantile(d,[0,.1,.5,.9,1]).round(4) if len(d) else None)
Path('study/carrier-pigment-anchors.json').write_text(json.dumps(out,indent=2))
