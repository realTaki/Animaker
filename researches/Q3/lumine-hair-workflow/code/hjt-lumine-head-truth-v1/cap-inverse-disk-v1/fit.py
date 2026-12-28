"""Input-only cap inverse disk experiment. No source P/I, depth, held reads."""
from pathlib import Path
import sys,time,hashlib,json
from base.fit.mask_row_inverse import MaskView,infer_frame,render_mask,mask_iou
from scipy.optimize import minimize
from scipy.special import expit
from scipy.ndimage import binary_fill_holes
from PIL import Image,ImageDraw
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
OBS=HERE.parent/'isolated_cap_fringe_private'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rec=json.loads((OBS/'observation-receipt.json').read_text());target=np.asarray(rec['target']);scale=rec['scale'];size=640
def load_view(a):
 p=OBS/a['observation_mask']['path'];assert sha(p)==a['observation_mask']['sha256']
 with Image.open(p) as im:m=np.asarray(im)>0
 return MaskView(m,np.asarray(a['view_rotation_R']),target,scale,f"{a['yaw_deg']}_{a['elevation_deg']}")
fit=[load_view(a)for a in rec['views']['fit']];validation=[load_view(a)for a in rec['views']['validation']]
frame=infer_frame(fit)
def mask_span(v):
 _,x=np.where(v.mask);return (x.max()-x.min())/v.scale/frame.height
theta0=2.15;rz=1/(1-np.cos(theta0))
q0=np.r_[0.,0.,.5-rz,mask_span(fit[0])/2,mask_span(fit[2])/2,rz,0.,0.,0.,0.,np.log((theta0-.7)/(2.9-theta0)),0.,0.,0.,0.,0.]
LO=np.r_[[-.35,-.35,-.65,.12,.12,.30],np.full(4,-.50),-2.8,np.full(4,-.65),-.50]
HI=np.r_[[.35,.35,.35,.90,.90,1.20],np.full(4,.50),2.8,np.full(4,.65),.50]
LO2=LO.copy();HI2=HI.copy();LO2[11:15]=-2.;HI2[11:15]=2.
assert len(q0)==16
def indices(nphi,nr):
 I=[]
 for j in range(nphi):I.append([0,1+j,1+(j+1)%nphi])
 for i in range(nr-1):
  for j in range(nphi):
   a=1+i*nphi+j;b=1+i*nphi+(j+1)%nphi;c=a+nphi;d=b+nphi
   I.extend([[a,c,b],[b,c,d]])
 return np.asarray(I,np.int32)
def mesh(q,arm,nphi=48,nr=18):
 c=q[:3];r=q[3:6];a=np.linspace(0,2*np.pi,nphi,endpoint=False);s=np.arange(1,nr+1)/nr;S,A=np.meshgrid(s,a,indexing='ij')
 hem=q[10]+(q[11]*np.cos(A)+q[12]*np.sin(A)+q[13]*np.cos(2*A)+q[14]*np.sin(2*A) if arm=='variable' else 0.)
 T=S*(.7+2.2*expit(hem))
 radial=np.exp(q[6]*np.sin(np.pi*S)+q[7]*S+q[8]*S*np.cos(A)+q[9]*S*np.sin(A)+q[15]*S*S+
                (S*(q[11]*np.cos(2*A)+q[12]*np.sin(2*A)+q[13]*np.cos(3*A)+q[14]*np.sin(3*A)) if arm=='fixed' else 0.))
 # Pole independent of azimuth. Positive radial length and boundary <pi
 # define a disk with explicit single open hem, not a filled solid.
 X=np.stack([radial*np.sin(T)*np.cos(A),radial*np.sin(T)*np.sin(A),radial*np.cos(T)],axis=-1).reshape(-1,3)
 P=np.r_[[[0,0,1]],X]*r+c;P=P*frame.height+frame.center
 return P,indices(nphi,nr)
def cull(P,I,v):
 j=P[I];fn=np.cross(j[:,1]-j[:,0],j[:,2]-j[:,0]);return I[(fn@v.R[2])>0]
def exact(P,I,v):return render_mask(P,cull(P,I,v),v)
N=128
def proxy_mask(P,I,v):
 ii=cull(P,I,v);u=(P-v.target)@v.R.T;xy=np.c_[N/2+v.scale*N/640*u[:,0]-.5,N/2-v.scale*N/640*u[:,1]-.5]
 im=Image.new('1',(N,N));draw=ImageDraw.Draw(im)
 for tri in ii:
  a=xy[tri];draw.polygon([(float(x),float(y)) for x,y in a],fill=1)
 return np.asarray(im,dtype=bool)
def holes(m):return binary_fill_holes(m)&~m
small=[]
for v in fit:
 m=np.asarray(Image.fromarray(np.uint8(v.mask)*255).resize((N,N),Image.Resampling.BOX))>=128;h=holes(m);small.append((v,m,h))
def objective(q,arm):
 P,I=mesh(q,arm,24,12);ious=[];bad=[]
 for v,m,h in small:
  p=proxy_mask(P,I,v);ious.append(mask_iou(p,m))
  if h.sum()>4:bad.append((p&h).sum()/h.sum())
 return float(1-np.mean(ious)+.20*np.mean(bad or [0])+.0005*np.mean((q-q0)**2))
def quality(P,I,q):
 A=P[I];cross=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]);ar=np.linalg.norm(cross,axis=1)*.5;c=q[:3]*frame.height+frame.center
 # Positive dot with outward radius under axis scaling, conservative fold check.
 outward=np.sum(cross*(A.mean(1)-c),axis=1);edges=Counter();dirs=Counter()
 for tri in I:
  for a,b in zip(tri,np.roll(tri,-1)):
   a=int(a);b=int(b);edges[tuple(sorted([a,b]))]+=1;dirs[(a,b)]+=1
 boundary=sum(v==1 for v in edges.values());non=sum(v>2 for v in edges.values());same=sum(v==2 and dirs[e]!=1 for e,v in edges.items());deg=int((ar<=1e-12).sum());fold=int((outward<=0).sum());chi=len(P)-len(edges)+len(I)
 return dict(vertices=len(P),triangles=len(I),boundary_edges=boundary,euler=chi,degenerate=deg,nonmanifold=non,inconsistent_winding=same,outward_fold_faces=fold,min_triangle_area=float(ar.min()),valid=bool(boundary==48 and chi==1 and not non and not same and not deg and not fold))
def val(q,arm):
 P,I=mesh(q,arm);rows=[]
 for v in validation:
  m=exact(P,I,v);h=holes(v.mask);ph=holes(m);rows.append(dict(view=v.name,iou=mask_iou(m,v.mask),ref_hole_pixels=int(h.sum()),candidate_hole_pixels=int(ph.sum()),source_hole_filled=float((m&h).sum()/h.sum()) if h.sum()>100 else None,hole_iou=mask_iou(h,ph) if h.sum()>100 else None))
 return dict(mean_IoU=float(np.mean([x['iou']for x in rows])),mean_source_hole_filled=float(np.mean([x['source_hole_filled']for x in rows if x['source_hole_filled'] is not None])),rows=rows,quality=quality(P,I,q))
def main():
 start=time.monotonic();out=dict(protocol_sha=sha(HERE/'protocol.json'),observation_receipt_sha=sha(OBS/'observation-receipt.json'),code_sha=sha(__file__),frame_height=frame.height,initial_parameters=q0.tolist(),arms=[])
 d=HERE/'candidate_only';d.mkdir(exist_ok=True)
 for arm in ['fixed','variable']:
  lo,hi=(LO,HI) if arm=='fixed' else (LO2,HI2);initial=np.clip(q0,lo+1e-6,hi-1e-6)
  st=time.monotonic();a0=objective(initial,arm);calls=[0]
  def fn(q):
   calls[0]+=1;return objective(q,arm)
  opt=minimize(fn,initial,method='Powell',bounds=list(zip(lo,hi)),options=dict(maxfev=360,xtol=.003,ftol=.0004))
  seconds=time.monotonic()-st;scores=[]
  for alpha in [0,.25,.5,.75,1.]:
   q=initial*(1-alpha)+opt.x*alpha;r=val(q,arm);r['blend']=alpha;scores.append(r)
  good=[x for x in scores if x['quality']['valid']]
  best=max(good or scores,key=lambda z:z['mean_IoU']);q=initial*(1-best['blend'])+opt.x*best['blend'];P,I=mesh(q,arm)
  p=d/f'{arm}.npz';np.savez_compressed(p,P=P,I=I)
  out['arms'].append(dict(arm=arm,seconds=seconds,optimizer_nfev=opt.nfev,optimizer_status=int(opt.status),initial_loss=a0,optimized_loss=float(opt.fun),active_controls=16,private_selected_q=q.tolist(),validation_scores=scores,selected=best,mesh_sha=sha(p)))
  print(arm,'loss',a0,opt.fun,'nfev',opt.nfev,'sec',seconds,'val',[(z['blend'],round(z['mean_IoU'],5),round(z['mean_source_hole_filled'],5),z['quality']['valid'])for z in scores],'selected',best['blend'],fflush=True) if False else print(arm,'loss',a0,opt.fun,'nfev',opt.nfev,'sec',seconds,'val',[(z['blend'],round(z['mean_IoU'],5),round(z['mean_source_hole_filled'],5),z['quality']['valid'])for z in scores],'selected',best['blend'],flush=True)
 f,b=out['arms'];x=f['selected'];y=b['selected'];out['variable_validation_gate']=bool(x['quality']['valid'] and y['quality']['valid'] and y['mean_IoU']>=x['mean_IoU']+.02 and y['mean_source_hole_filled']<=x['mean_source_hole_filled']+.03)
 out['elapsed']=time.monotonic()-start;p=HERE/'frozen-candidates.json';p.write_text(json.dumps(out,indent=2,allow_nan=False));(HERE/'BEFORE_HELD_SHA256').write_text(sha(p)+'  frozen-candidates.json\n')
 print('VALIDATION GATE',out['variable_validation_gate'],'frozen sha',sha(p),'seconds',out['elapsed'],flush=True)
if __name__=='__main__':main()
