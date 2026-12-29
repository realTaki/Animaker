from pathlib import Path
import sys,json,hashlib
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));obs=json.load(open(D/'ear-group/observations.json'))
cam={int(f):Camera(v['target_m'],v['picture_height_m'],v['yaw_deg'],v['pitch_deg'],size=(v['pixels'][1],v['pixels'][0]))for f,v in ct['cameras'].items()};train=ct['train'];print('train',train)
# Source-only conditional height sections at pitch zero; not observed hidden surface or canonical 3D truth.
sp={a:np.linspace(0,1,5)for a in ('broad','spike')};nom={'broad':'temple_front_blade_tip','spike':'ear_front_small_spike_tip'}
m=PosedGLB(D/'crescent/willow-v9.glb');parts={p.name:p for p in m.parts()};names={'broad':'Willow hair v2 | Fringe | right broad overlapping sweep/0','spike':'Willow hair v2 | Fringe | right outer crescent/0'}
# Real host triangle intersections at physical xy, want frontmost and rightmost depth; no collision claims from this sample.
def ray(xyz,tri,axis,p):
    a,b=[i for i in range(3)if i!=axis];V=xyz[tri];uv=V[:,:,[a,b]];u=uv[:,1]-uv[:,0];v=uv[:,2]-uv[:,0];d=np.linalg.det(np.stack((u,v),axis=2));sel=(abs(d)>1e-15)&(uv.min(1)<=p).all(1)&(uv.max(1)>=p).all(1);ids=np.where(sel)[0];q=p-uv[ids,0];s=(q[:,0]*v[ids,1]-q[:,1]*v[ids,0])/d[ids];t=(u[ids,0]*q[:,1]-u[ids,1]*q[:,0])/d[ids];ok=(s>=-1e-8)&(t>=-1e-8)&(s+t<=1+1e-8);ids=ids[ok];s=s[ok];t=t[ok];return V[ids,0,axis]+s*(V[ids,1,axis]-V[ids,0,axis])+t*(V[ids,2,axis]-V[ids,0,axis])
from collections import defaultdict
output={}
for n,src in nom.items():
 rec=ct['points'][src];print(src,rec.keys());
 yT=np.asarray(rec['world_m'])[1];tip=np.asarray(rec['world_m']);out=[]
 for delta in ([5,10,15,20,25]if n=='broad'else[4,8,12,16]):
  y=yT+delta/1000;rows={}
  for kind in ['left','right']:
   a=[];b=[];refs=[]
   for f in train:
    val=obs['frames'][str(f)][n]
    if val is None:continue
    c=cam[f];v=np.asarray(val[kind]);yp=c(np.array([[0,y,0]]))[0,1]
    if yp<v[:,1].min()or yp>v[:,1].max():continue
    xp=np.interp(yp,v[::-1,1],v[::-1,0]);basis=(c(np.eye(3))[:,0]-c(np.zeros((3,3)))[:,0]);of=c(np.array([[0,y,0]]))[0,0];a.append(basis[[0,2]]);b.append(xp-of);refs.append({'frame':f,'x_px':float(xp),'y_px':float(yp)})
   a=np.array(a);b=np.array(b);e=np.linalg.lstsq(a,b,rcond=None)[0];r=a@e-b;pts=np.array([e[0],y,e[1]]);rows[kind]={'support':len(a),'cond':float(np.linalg.cond(a)),'point_m':pts.tolist(),'RMS_px':float(np.sqrt(np.mean(r*r))),'max_px':float(abs(r).max()),'refs':refs,'admit':bool(len(a)>=4 and np.sqrt(np.mean(r*r))<=3.5 and max(abs(r))<=6)}
  if len(rows)==2:
   print(n,delta,[(k,r['support'],round(r['RMS_px'],2),round(r['max_px'],2),np.round(np.array(r['point_m'])*1000,2).tolist(),r['admit'])for k,r in rows.items()])
  out.append({'delta_mm':delta,'rails':rows})
 ht=[]
 for label,p in [('tip',tip)]+[(str(v['delta_mm'])+k,np.array(q['point_m']))for v in out for k,q in v['rails'].items()]:
  hits={}
  for axis in [0,2]:
   samp=ray(parts['head/0'].points,parts['head/0'].triangles,axis,p[[i for i in range(3)if i!=axis]])
   if len(samp):hits[str(axis)]={'min_mm':float(samp.min()*1000),'max_mm':float(samp.max()*1000),'absolute_point_mm':float(p[axis]*1000),'outside_near_mm':float((p[axis]-samp.max())*1000)}
  ht.append({'label':label,'head_ray_check':hits})
 print('HEAD',n,ht)
 output[n]={'source_tip_m':tip.tolist(),'section_projections':out,'physical_native_head_sample':ht}
(D/'ear-group/qualified-training-observations.json').write_text(json.dumps(output,indent=2))
