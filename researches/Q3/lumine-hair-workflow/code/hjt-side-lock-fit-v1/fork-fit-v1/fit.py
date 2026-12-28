"""Private mask-only fit. NO source or held IO in this module."""
import sys
from pathlib import Path
from base.fit.mask_row_inverse import *
from base.fit.mask_row_inverse import _bs
from base.fit.mask_section_topology import *
from base.fit.mask_section_topology import _row_evidence
from scipy.ndimage import label,distance_transform_edt
from scipy.optimize import least_squares
from collections import Counter
import numpy as np,json,hashlib,time,math
from PIL import Image
HERE=Path(__file__).resolve().parent
OBS=HERE.parent/'observations'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
smooth=lambda x: np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
RNG=PatchConfig()
def pts(q,t,angles):
 t=np.asarray(t,float);a=np.asarray(angles,float)
 return continuous_patch(q,np.repeat(t,len(a)),np.tile(a,len(t))).reshape(len(t),len(a),3)[...,:2]
def center(q,t):return np.c_[_bs(t)@q[:6],_bs(t)@q[6:12]]
def basis(axis):return np.stack([axis,[-axis[1],axis[0]]],axis=1)
def frame_and_views(part):
 p=OBS/part;r=json.load(open(p/'obs-camera.json'))
 v=[MaskView(np.asarray(Image.open(p/f'{k:02d}-global.png'))>0,np.array(c['view_rotation_R']),np.array(r['camera_target']),r['scale'],str(k)) for k,c in enumerate(r['fit'])]
 return v,fit_patch(v[:6],v[6:])
def major_centroid_pairs(v,f,diag):
 cfg=SectionConfig();n=cfg.resolution;dx=2*cfg.half_extent/n;grid=(np.arange(n)+.5)*dx-cfg.half_extent;X,Y=np.meshgrid(grid,grid);xy=np.stack([X,Y],axis=-1)
 coord=[];o=[SectionObservation(a) for a in v]
 for a in v:
  r=a.R[0];pix=np.floor(a.size[1]/2+a.scale*(f.height*(X*r[0]+Y*r[1])+(f.center-a.target)@r)).astype(int)
  coord.append((pix,(pix<0)|(pix>=a.size[1])))
 pairs=[]
 for row in diag['rows']:
  if row['status']!='disconnected_section_evidence':continue
  t=row['t'];z=f.center[2]+f.height*(.5-t);m=np.ones((n,n),bool)
  for a,(i,off) in zip(o,coord):
   d=_row_evidence(a,z,dx*f.height,cfg);m &= d['allowed'][np.clip(i,0,len(d['allowed'])-1)]|off
  l,nc=label(m,np.ones((3,3),int));groups=[]
  for j in range(1,nc+1):
   p=xy[l==j]
   if len(p)*dx*dx>=cfg.minimum_component_area:groups.append(p)
  groups=sorted(groups,key=len,reverse=True)
  if len(groups)>=2 and len(groups[1])>=.075*len(groups[0]):
   pairs.append((t,groups[0],groups[1]))
 return pairs
def settings(v,f,diag,q):
 pairs=major_centroid_pairs(v,f,diag);assert len(pairs)>=3
 t0=max(.10,min(a[0] for a in pairs)-.055);tend=min(1.,max(a[0] for a in pairs)+.065)
 shifts=np.array([a[2].mean(0)-a[1].mean(0) for a in pairs]);axis=np.linalg.eigh(shifts.T@shifts)[1][:,-1]
 if axis@shifts[0]<0:axis=-axis
 M=basis(axis)
 base=pts(q,[t0],np.linspace(0,2*np.pi,12,endpoint=False))[0]-center(q,[t0])[0]
 opts=[]
 for j in range(12):
  ind=(j+np.arange(7))%12
  if np.mean(base[ind]@axis)<0:opts.append((abs(base[j]@axis)+abs(base[(j+6)%12]@axis),j))
 start=min(opts)[1]
 # Initial branch assignment from high-area components and a common split direction;
 # ambiguous ghost component not copied, only center/scale initialization.
 D=[];SC=[]
 for t,a,b in pairs:
  if (b.mean(0)-a.mean(0))@axis<0:a,b=b,a
  c=center(q,[t])[0];g=max(.25,float(smooth((t-t0)/.08)))
  D.append((t,(a.mean(0)-c)/g,(b.mean(0)-c)/g))
  base=pts(q,[t],np.linspace(0,2*np.pi,12,endpoint=False))[0]@M;span=np.maximum(np.ptp(base,axis=0),.02)
  SC.append([np.clip(np.ptp(a@M,axis=0)/span,.23,1.1),np.clip(np.ptp(b@M,axis=0)/span,.23,1.1)])
 offsets=[]
 dt=np.array([(x[0]-t0)/(tend-t0) for x in D]);A=np.c_[1-dt,dt]
 for k in [1,2]:offsets.append(np.linalg.lstsq(A,np.array([x[k] for x in D]),rcond=None)[0])
 z0=np.r_[np.clip(np.asarray(offsets).ravel(),-.26,.26),np.median(np.asarray(SC),axis=0).ravel()]
 return dict(t0=t0,tend=tend,axis=axis,start=start,init=z0,pair_rows=[float(x[0]) for x in pairs])
def connected(q,bq,t,st):
 t=np.asarray(t);u=np.clip((t-st['t0'])/(1-st['t0']),0,1);g=smooth((t-st['t0'])/.08)
 p=pts(bq,t,np.linspace(0,2*np.pi,12,endpoint=False));c=center(bq,t);M=basis(st['axis'])
 a=(p-c[:,None,:])@M
 d=np.c_[(1-u)**2,2*u*(1-u),u*u]@q[:6].reshape(3,2);s=(1-u)[:,None]*q[6:8]+u[:,None]*q[8:10]
 a=a*(1+g[:,None]*(s-1))[:,None,:];ang=g*((1-u)*q[10]+u*q[11]);ca=np.cos(ang);sa=np.sin(ang)
 b=np.stack([a[...,0]*ca[:,None]-a[...,1]*sa[:,None],a[...,0]*sa[:,None]+a[...,1]*ca[:,None]],axis=-1)
 return b@M.T+c[:,None,:]+(g[:,None]*d)[:,None,:]
def branch(q,bq,t,st,k):
 t=np.asarray(t);u=np.clip((t-st['t0'])/(st['tend']-st['t0']),0,1);g=smooth((t-st['t0'])/.08);c=center(bq,t);M=basis(st['axis'])
 a0=(st['start']+6*k)*2*np.pi/12
 root=pts(bq,t,a0+np.arange(7)*np.pi/6);full=pts(bq,t,a0+np.arange(7)*2*np.pi/7)
 d=(1-u)[:,None]*q[:8].reshape(2,2,2)[k,0]+u[:,None]*q[:8].reshape(2,2,2)[k,1]
 s=q[8:].reshape(2,2)[k][None,:];release=np.ones(len(t)) if k==1 or st['tend']>=.99999 else 1-smooth((t-st['tend'])/.10)
 s=1+release[:,None]*(s-1);d=d*release[:,None]
 taper=np.ones(len(t)) if k==0 or st['tend']>=.99999 else smooth((st['tend']-t)/.07)
 shape=(((full-c[:,None,:])@M)*s[:,None,:])@M.T
 full=c[:,None,:]+shape*taper[:,None,None]+d[:,None,:]
 return (1-g[:,None,None])*root+g[:,None,None]*full
def add_rings(v,idx,ringlist,points,last_tip):
 for p in points:
  nxt=list(range(len(v),len(v)+len(p)));v.extend(p.tolist());n=len(idx)
  for j in range(n):
   k=(j+1)%n;ringlist.extend([[idx[j],nxt[j],idx[k]],[idx[k],nxt[j],nxt[k]]])
  idx=nxt
 tip=len(v);v.append(last_tip.tolist())
 for j in range(len(idx)):ringlist.append([idx[j],tip,idx[(j+1)%len(idx)]])
def make_mesh(q,bq,st,f,arm):
 if arm=='connected':
  t=np.arange(32)/32;p=connected(q,bq,t,st).reshape(-1,2);v=np.c_[p,np.repeat(.5-t,12)]
  tip=connected(q,bq,np.array([1.]),st)[0,0];v=np.r_[v,[[tip[0],tip[1],-.5]]];_,I=tessellate_patch(bq,f);return v*f.height+f.center,I
 # Actual one-to-two topological junction: exact shared trunk ring arcs; shared
 # chord has opposite orientation in two branch loops, no duplicate root faces.
 nt=max(6,min(24,int(round(st['t0']*32))+1));ts=np.linspace(0,st['t0'],nt)
 p=pts(bq,ts,np.arange(12)*2*np.pi/12);v=np.c_[p.reshape(-1,2),np.repeat(.5-ts,12)].tolist();I=[]
 for i in range(nt-1):
  for j in range(12):
   a=i*12+j;b=i*12+(j+1)%12;c=a+12;d=b+12;I.extend([[a,c,b],[b,c,d]])
 nnew=(756-len(I)-14)//14;lengths=np.array([1-st['t0'],st['tend']-st['t0']])
 n0=int(round(nnew*lengths[0]/lengths.sum()));ns=[max(3,min(nnew-3,n0)),0];ns[1]=nnew-ns[0]
 if min(ns)<3:raise ValueError('insufficient branch tessellation budget')
 for k,end in enumerate([1.,st['tend']]):
  rootidx=[(nt-1)*12+(st['start']+6*k+j)%12 for j in range(7)]
  t=np.linspace(st['t0'],end,ns[k]+2)[1:-1]
  pp=branch(q,bq,t,st,k);P=np.concatenate([pp,np.broadcast_to((.5-t)[:,None,None],(len(t),7,1))],axis=-1)
  xy=branch(q,bq,np.array([end]),st,k)[0,0];tip=np.array([xy[0],xy[1],.5-end])
  add_rings(v,rootidx,I,P,tip)
 assert len(I)<=756
 return np.asarray(v)*f.height+f.center,np.asarray(I,np.int32)
def mesh_quality(P,I):
 area=np.linalg.norm(np.cross(P[I[:,1]]-P[I[:,0]],P[I[:,2]]-P[I[:,0]]),axis=1)*.5
 ctr=Counter();dirs=Counter();adj={}
 for tri in I:
  for a,b in zip(tri,np.roll(tri,-1)):
   a=int(a);b=int(b);ctr[tuple(sorted([a,b]))]+=1;dirs[(a,b)]+=1
   adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
 seen=set();cc=0
 for i in adj:
  if i in seen:continue
  cc+=1;stack=[i];seen.add(i)
  while stack:
   for k in adj[stack.pop()]:
    if k not in seen:seen.add(k);stack.append(k)
 nonman=sum(n>2 for n in ctr.values());same=sum(n==2 and dirs[e]!=1 for e,n in ctr.items());bnd=sum(n==1 for n in ctr.values())
 return dict(V=len(P),T=len(I),area_min=float(area.min()),degenerate=int(np.sum(area<=1e-12)),nonmanifold=nonman,same_orientation_shared_edges=same,boundary_edges=bnd,connected=cc,euler=len(P)-len(ctr)+len(I),valid=bool(not nonman and not same and not np.any(area<=1e-12) and bnd==12 and cc==1))
def overlap_check(q,bq,st):
 # Exact axis-separation suffices to prove no same-height polygon intersections
 # for monotone section model; discretized count is diagnostic only.
 t=np.linspace(st['t0']+.004,st['tend']-.004,100)
 a=branch(q,bq,t,st,0)@st['axis'];b=branch(q,bq,t,st,1)@st['axis'];over=np.maximum(a.max(1)-b.min(1),0)
 return dict(rows=len(t),axis_overlap_max=float(over.max()),axis_overlap_over_0p003=int(np.sum(over>.003)),axis_separation_gate=bool(over.max()<=.003))
def observed_data(v,f,st):
 t=np.linspace(.025,.975,43);t=t[t>=st['t0']];xx=np.linspace(-.62,.62,160);D=[];Y=[];OK=[];CLIP=.035
 for a in v:
  r=a.R[0];pixels=np.floor(a.size[1]/2+a.scale*(xx*f.height+(f.center-a.target)@r)).astype(int);valid=(pixels>=0)&(pixels<a.size[1]);pix=np.clip(pixels,0,a.size[1]-1)
  targets=[]
  for z in f.center[2]+f.height*(.5-t):
   row=int(round(a.size[0]/2-a.scale*(z-a.target[2])-.5));m=a.mask[max(0,row-1):min(row+2,a.size[0])].sum(0)>=2
   sd=(np.maximum(distance_transform_edt(m)-.5,0)-np.maximum(distance_transform_edt(~m)-.5,0))/(a.scale*f.height)
   targets.append(np.clip(sd[pix],-CLIP,CLIP))
  D.append(r[:2]);Y.append(targets);OK.append(np.broadcast_to(valid,(len(t),len(xx))))
 return t,xx,np.asarray(D),np.asarray(Y),np.asarray(OK)
def fit_arm(bq,v,st,f,arm):
 t,xx,D,Y,OK=observed_data(v[:6],f,st);clip=.035
 x0=st['init'] if arm=='branch' else np.r_[np.zeros(6),np.ones(4),np.zeros(2)]
 lo=np.r_[np.full(8,-.30),np.full(4,.15)] if arm=='branch' else np.r_[np.full(6,-.25),np.full(4,.15),np.full(2,-1.5)]
 hi=np.r_[np.full(8,.30),np.full(4,1.4)] if arm=='branch' else np.r_[np.full(6,.25),np.full(4,1.7),np.full(2,1.5)]
 x0=np.clip(x0,lo+1e-6,hi-1e-6);prior=np.r_[np.full(8,.10),np.full(4,.40)] if arm=='branch' else np.r_[np.full(6,.10),np.full(4,.4),np.full(2,.6)]
 def interval(P):
  pr=np.einsum('vi,tpi->vtp',D,P)
  return np.minimum(xx[None,None,:]-pr.min(2)[...,None],pr.max(2)[...,None]-xx[None,None,:])
 def residual(q):
  if arm=='connected':sd=interval(connected(q,bq,t,st));extra=[]
  else:
   a=branch(q,bq,t,st,0);b=branch(q,bq,t,st,1);sd2=interval(b);sd2[:,t>=st['tend']]=-100
   sd=np.maximum(interval(a),sd2)
   axisover=np.maximum((a@st['axis']).max(1)-(b@st['axis']).min(1)-.002,0);extra=12*axisover[t<st['tend']]/.004
  return np.r_[(np.clip(sd,-clip,clip)[OK]-Y[OK])/.01,.25*(q-x0)/prior,extra]
 start=time.monotonic();opt=least_squares(residual,x0,bounds=(lo,hi),loss='soft_l1',f_scale=1,max_nfev=35,ftol=1e-6,xtol=1e-6,gtol=1e-6)
 sec=time.monotonic()-start
 scores=[]
 for a in [0,.25,.5,.75,1.]:
  cand=(1-a)*x0+a*opt.x;P,I=make_mesh(cand,bq,st,f,arm);m=mesh_quality(P,I);o=overlap_check(cand,bq,st) if arm=='branch' else {}
  score=float(np.mean([mask_iou(render_mask(P,I,z),z.mask) for z in v[6:]]))
  valid=bool(m['valid'] and o.get('axis_separation_gate',True))
  scores.append(dict(blend=a,score=score,quality=m,overlap=o,valid=valid))
 # Report strongest validation case for raw diagnostic; if no valid candidate
 # never silently promote highest score. Keep candidate freeze for evaluation.
 valid=[s for s in scores if s['valid']];best=max(valid or scores,key=lambda x:x['score']);chosen=(1-best['blend'])*x0+best['blend']*opt.x
 P,I=make_mesh(chosen,bq,st,f,arm)
 return P,I,dict(arm=arm,active_controls=12,base_controls=26,derived_settings=3 if arm=='branch' else 2,nfev=opt.nfev,optimizer_seconds=sec,cost=float(opt.cost),scores=scores,selected=best,raw_best=max(scores,key=lambda x:x['score']),initialized=qclean(x0),optimized=qclean(opt.x),selected_private=qclean(chosen))
def qclean(q):return np.asarray(q,float).tolist()
def main():
 start=time.monotonic();out=dict(protocol_sha=sha(HERE/'protocol.json'),code_sha=sha(__file__),parts=[])
 dd=HERE/'candidate_only';dd.mkdir(exist_ok=True)
 for part in ['side_lock_1','side_lock_2']:
  v,baseline=frame_and_views(part);f=baseline['frame'];bq=baseline['q'];diag=inspect_sections([SectionObservation(a) for a in v[:6]],f)
  P,I=baseline['P'],baseline['I'];np.savez_compressed(dd/f'{part}-baseline.npz',P=P,I=I)
  baseval=float(np.mean([mask_iou(render_mask(P,I,a),a.mask) for a in v[6:]]))
  item=dict(part=part,frame_height=f.height,baseline_val=baseval,baseline_mesh=mesh_quality(P,I),section_model_class=diag['model_class'],robust_run=diag['longest_confirmed_run'],section_report_status=[dict(t=r['t'],status=r['status'])for r in diag['rows']],candidates=[])
  if diag['longest_confirmed_run']<3:
   item['branch_admitted']=False;item['scope']='insufficient observed sustained section-gap evidence; no branch forced'
  else:
   item['branch_admitted']=True;st=settings(v[:6],f,diag,bq);item['settings']={k:qclean(x) if isinstance(x,np.ndarray) else x for k,x in st.items() if k!='init'}
   for arm in ['connected','branch']:
    P,I,res=fit_arm(bq,v,st,f,arm);np.savez_compressed(dd/f'{part}-{arm}.npz',P=P,I=I)
    item['candidates'].append(res);print(part,arm,'val',res['selected']['score'],'best',res['raw_best']['score'],'valid',res['selected']['valid'],'nfev',res['nfev'],'quality',res['selected']['quality'],'overlap',res['selected']['overlap'],flush=True)
   c,b=item['candidates'];item['branch_validation_admission']=bool(b['selected']['valid'] and b['selected']['score']>=baseval+.01 and b['selected']['score']>=c['selected']['score']+.005)
   print(part,'baseval',baseval,'branch admission',item['branch_validation_admission'],'settings',item['settings'],flush=True)
  out['parts'].append(item)
 out['elapsed']=time.monotonic()-start
 out['candidate_sha256']={p.name:sha(p) for p in sorted(dd.glob('*.npz'))}
 p=HERE/'frozen-candidates.json';p.write_text(json.dumps(out,indent=2,allow_nan=False))
 (HERE/'BEFORE_HELD_SHA256').write_text(sha(p)+'  frozen-candidates.json\n')
 print('frozen',sha(p),'sec',out['elapsed'],flush=True)
if __name__=='__main__':main()
