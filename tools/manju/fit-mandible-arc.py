"""Fit fixed anterior mandible shape to the reliable skin-termination arc.
The measured source dark/shadow transition is a visible jaw-line proxy,
not a guarantee of the actor's actual 3D vertex correspondence. Use only
fit views to estimate the two amplitudes; all held-out arc samples remain
frozen and are reported separately. Requires a prior actual geometry
receipt's explicit head vertex labels; no video frame is stored in code."""
import argparse,json,sys,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('actual_head',type=Path);p.add_argument('head_labels',type=Path);p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/fitting'));from multiview import decode_local_video,physical_pose,project
C=json.loads(a.calibration.read_text());cfg=C['config'];H=json.loads(a.actual_head.read_text());V=np.array(H['vertices']);L=json.loads(a.head_labels.read_text());D=json.loads((root/'reference/manju/head-neck-dense.json').read_text());F=decode_local_video(a.video,360,640);h=cfg['head_height_px']/2;CX,CY=np.array(cfg['image_center'])/2
assert len(L)==len(V)
# Exact second-level descendants of front portion of the original coarse
# mandible ring. Original edge insertion order matches subdivideMesh.
edges={}
for face in D['faces']:
 for i,j in enumerate(face):
  k=tuple(sorted((j,face[(i+1)%len(face)])))
  if k not in edges:edges[k]=len(D['vertices'])+len(edges)
ring=D['semanticRings']['mandible'];path=[]
for q in range(-5,5):
 i,j=ring[q%len(ring)],ring[(q+1)%len(ring)];k=edges[tuple(sorted((i,j)))]
 for label in ['v/'+str(i),'e/'+'|'.join(sorted((str(i),str(k)))),'v/'+str(k),'e/'+'|'.join(sorted((str(k),str(j))))]:path.append(L.index(label))
path.append(L.index('v/'+str(ring[5])))
def project_px(W,cam):
 Q=project(physical_pose(W,C['common_pose']),cam['yaw_deg'],cam['offset']);return np.c_[Q[:,0]*h+CX,CY-Q[:,1]*h]
def arc(U,x):
 a=U[path][:-1];b=U[path][1:];d=(b-a)[:,0];t=(x[:,None]-a[None,:,0])/np.where(abs(d)>1e-8,d,1e-8);ok=(t>=0)&(t<=1)&(abs(d)>1e-8);Y=a[:,1]+t*(b-a)[:,1]
 return np.max(np.where(ok,Y,-999),axis=1)
def facepix(a):
 r,g,b=a.astype(int).T;return (r>222)&(g>182)&(g<241)&(r-g>13)&(r-b>18)
O=[]
# Observations selected once from raw source, using a conservative narrow
# band around the prior actual projected arc, requiring preceding face
# skin and a repeatable transition across three source columns.
for q in C['fit']+C['holdout']:
 if abs((q['yaw_deg']+180)%360-180)>76:continue
 uv=project_px(V,q);xx=np.arange(np.ceil(uv[path,0].min()+12),np.floor(uv[path,0].max()-12),3,dtype=int);yy=arc(uv,xx);xy=[]
 for x,Y in zip(xx,yy):
  y=round(Y);vert=np.array([facepix(F[q['frame']][:,i]) for i in [x-1,x,x+1]]).sum(0)>=2
  if not all(vert[y-12:y-8]):continue
  cand=[j for j in range(y-8,y+12) if all(vert[j-4:j]) and not vert[j:j+2].any()]
  if cand:xy.append([x,cand[0]-.5])
 if len(xy)>=8:O.append((q,np.array(xy)))
assert sum(q['split']=='fit' for q,_ in O)>=8 and sum(q['split']=='holdout' for q,_ in O)>=4
def sm(t):t=np.clip(t,0,1);return t*t*(3-2*t)
x,y,z=V.T;w=sm((y+.06)/.07)*sm((.095-y)/.045)*sm((z-.12)/.10);B=np.c_[w*np.exp(-.5*(x/.06)**2),w*np.exp(-.5*((abs(x)-.12)/.06)**2)]
def deformed(c):
 W=V.copy();W[:,1]+=B@c;return W
def errors(c,split):
 W=deformed(c);return [(cam['frame'],arc(project_px(W,cam),xy[:,0])-xy[:,1]) for cam,xy in O if cam['split']==split]
def residual(c):
 rr=[r/np.sqrt(len(r)) for _,r in errors(c,'fit')];return np.r_[*rr,np.array(c)*32]
opt=least_squares(residual,[0,0],bounds=(-.025,.025),loss='soft_l1',f_scale=1)
max_move=float(abs(deformed(opt.x)-V).max())
summary={};results=[]
for group in ['fit','holdout']:
 base=errors([0,0],group);cand=errors(opt.x,group)
 summary[group]={'views':len(base),'mean_actual_source_halfres_px':[float(np.mean([abs(r).mean() for _,r in k])) for k in (base,cand)]}
 for (n,r),(_,s) in zip(base,cand):results.append(dict(frame=n,split=group,old=float(abs(r).mean()),new=float(abs(s).mean()),samples=len(r)))
out={'coeff':opt.x.tolist(),'max_move':max_move,'summary':summary,'scope':'observed bright facial skin termination/crease vs projected actual front mandible ring; not the full silhouette; selected on fit only','path_indices':path,'observations':[dict(frame=q['frame'],split=q['split'],xy=xy.tolist()) for q,xy in O],'results':results}
a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ('coeff','max_move','summary')},indent=2))
