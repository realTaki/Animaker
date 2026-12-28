"""Only after candidate freeze, source geometry/depth and held isolation diagnostic."""
from pathlib import Path
import sys,hashlib,json,time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_fill_holes
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fp=HERE/'frozen-candidates.json';locked=sha(fp);assert (HERE/'BEFORE_HELD_SHA256').read_text().split()[0]==locked
fr=json.loads(fp.read_text());assert not fr['variable_validation_gate']
for a in fr['arms']:assert sha(HERE/'candidate_only'/f'{a["arm"]}.npz')==a['mesh_sha']
sys.path.insert(0,str(PARENT.parent/'hjt-side-lock-fit-v1'))
from fit_masks_only import raster
# Load only prior renderer definitions for actual component isolation now,
# after immutable candidates. No new source download or fit/reoptimization.
script=(PARENT/'isolated_cap_fringe_private.py').read_text().split('from scipy.ndimage import label,binary_fill_holes',1)[0]
# Previous script uses __file__ for source directory, temporary namespace.
ns={'__file__':str(PARENT/'isolated_cap_fringe_private.py')};exec(compile(script,str(PARENT/'isolated_cap_fringe_private.py'),'exec'),ns)
render=ns['render'];cap=ns['cap'];Pgt=ns['P'];Igt=ns['I'][cap];target=ns['target'];scale=ns['scale'];base=ns['base']
from collections import Counter
H=fr['frame_height'];obs=json.loads((PARENT/'isolated_cap_fringe_private/observation-receipt.json').read_text())
# Recompute only original input-derived cardinal frame, with exact fit-mask recipe.
from base.fit.mask_row_inverse import MaskView,infer_frame
v=[]
for r in obs['views']['fit']:
 with Image.open(PARENT/'isolated_cap_fringe_private'/r['observation_mask']['path']) as im:m=np.asarray(im)>0
 v.append(MaskView(m,np.array(r['view_rotation_R']),target,scale))
frame=infer_frame(v);assert frame.height==H
def sample(P,I,seed,n=10000):
 rng=np.random.default_rng(seed);tri=P[I];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);r=rng.choice(len(I),n,p=a/a.sum());xy=rng.random((n,2));xy[xy.sum(1)>1]=1-xy[xy.sum(1)>1]
 return tri[r,0]+xy[:,0:1]*(tri[r,1]-tri[r,0])+xy[:,1:2]*(tri[r,2]-tri[r,0])
B=sample(Pgt,Igt,4126);truthKD=cKDTree(B)
def sym(P,I):
 A=sample(P,I,4125);d1,_=truthKD.query(A);d2,_=cKDTree(A).query(B)
 return float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)/H)
def candidate_raster(P,I,R):
 tri=P[I];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);return raster(P-target,I[n@R[2]>0],R,640,scale)
def hole(m):return binary_fill_holes(m)&~m
def iou(a,b):
 u=(a|b).sum();return float((a&b).sum()/u) if u else None
helddir=HERE/'held_cap_eval_only';helddir.mkdir(exist_ok=True);refs=[];meta=[]
for j,r in enumerate([x for g in ['held_yaw','held_elevation'] for x in base['groups'][g]['head_hair']]):
 y,e=r['yaw_deg'],r['elevation_deg'];im,z,tid,m,c=render(cap,y,e)
 for k in ['view_rotation_R','view_translation_t','orthographic_affine_2x3','orthographic_offset_px']:assert np.allclose(c[k],r[k],rtol=0,atol=1e-10)
 ep=helddir/f'{j:02d}-eval.npz';np.savez_compressed(ep,mask=m,depth=z,triangle_id=tid)
 c.update(dict(file=ep.name,sha256=sha(ep),area=int(m.sum()),hole_pixels=int(hole(m).sum())));meta.append(c);refs.append((c,m,z))
rp=helddir/'receipt.json';rp.write_text(json.dumps(meta,indent=2));print('sealed held once',sha(rp),len(refs),flush=True)
# Diagnostic only: measure whether source is a single-valued radial graph at
# the two already selected observation-derived cage centers, not fit centers
# to source. Test positive ray intersections and contiguous angular domain.
def radial_domain(c,nt=60,np_=96):
 pp=Pgt[Igt];v0=pp[:,0];e1=pp[:,1]-v0;e2=pp[:,2]-v0;S=c-v0;Q=np.cross(S,e1)
 theta=(np.arange(nt)+.5)*np.pi/nt;phi=np.arange(np_)*2*np.pi/np_;T,A=np.meshgrid(theta,phi,indexing='ij');D=np.stack([np.sin(T)*np.cos(A),np.sin(T)*np.sin(A),np.cos(T)],axis=-1).reshape(-1,3)
 counts=np.zeros(len(D),int)
 for k in range(0,len(D),96):
  d=D[k:k+96];h=np.cross(d[:,None,:],e2[None,:,:]);a=np.einsum('ti,kti->kt',e1,h);good=abs(a)>1e-12
  inv=np.divide(1.,a,out=np.zeros_like(a),where=good)
  u=np.einsum('ti,kti->kt',S,h)*inv;v=np.einsum('ki,ti->kt',d,Q)*inv;dist=np.einsum('ti,ti->t',e2,Q)[None,:]*inv
  hit=good&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(dist>1e-8)
  # Shared edges can create duplicate same-depth hits; cluster ray distances.
  for j in range(len(d)):
   z=np.sort(dist[j][hit[j]])
   if len(z):counts[k+j]=1+int(np.sum(np.diff(z)>H*1e-5))
 C=counts.reshape(nt,np_);dirs_hit=int((C>0).sum());multiple=int((C>1).sum());holes=[]
 for j in range(np_):
  inds=np.flatnonzero(C[:,j]>0)
  if not len(inds):continue
  # number of missing angles between north pole and last occupied sample;
  # prefix condition of this model. Count gaps >=2 sampled theta rows.
  miss=np.flatnonzero(C[:inds[-1]+1,j]==0)
  if len(miss)>=2 and np.any(np.diff(miss)==1):holes.append(j)
 g=np.cross(e1,e2);ar=np.linalg.norm(g,axis=1);sign=np.sum(g*(pp.mean(1)-c),axis=1)
 return dict(ray_grid=[nt,np_],directions_with_hit=dirs_hit,multi_distinct_hit_directions=multiple,multi_hit_frac=multiple/max(1,dirs_hit),azimuths_with_prefix_missing_two_consecutive= len(holes),azimuth_count=np_,radially_inward_triangle_area_fraction=float(ar[sign<=0].sum()/ar.sum()),scope='Fixed selected fitted center and original geometry, radial diagnostic only. No inference that all centers impossible or source copied.')
out=dict(scope='Preregistered cap held11 diagnostic after fit freeze, no further candidate selection or new views; variable already rejected validation. Source cap first isolated held now; common full-head cameras known previously.',frozen_sha=locked,held_receipt_sha=sha(rp),results=[])
images=[]
for a in fr['arms']:
 arm=a['arm'];cand=np.load(HERE/'candidate_only'/f'{arm}.npz');P,I=cand['P'],cand['I'];rows=[];frames=[]
 for r,g,z in refs:
  R=np.array(r['view_rotation_R']);p=candidate_raster(P,I,R);m=np.isfinite(p);both=m&g;h=hole(g);ph=hole(m)
  rows.append(dict(yaw=r['yaw_deg'],elev=r['elevation_deg'],IoU=iou(m,g),depth_MAE_norm=float(np.mean(abs(p[both]-z[both]))/H) if both.any() else None,source_hole_pixels=int(h.sum()),candidate_hole_pixels=int(ph.sum()),source_hole_false_fill=float((m&h).sum()/h.sum())if h.sum()>100 else None,hole_IoU=iou(h,ph) if h.sum()>100 else None));frames.append((m,g))
 c=np.asarray(a['private_selected_q'][:3])*frame.height+frame.center
 d=dict(arm=arm,V=len(P),T=len(I),normalized_sym_RMS=sym(P,I),held_mean_IoU=float(np.mean([r['IoU']for r in rows])),held_depth_MAE_norm=float(np.mean([r['depth_MAE_norm']for r in rows if r['depth_MAE_norm']is not None])),held_source_hole_false_fill=float(np.mean([r['source_hole_false_fill']for r in rows if r['source_hole_false_fill']is not None])),held_hole_IoU=float(np.mean([r['hole_IoU']for r in rows if r['hole_IoU']is not None])),domain_diagnostic=radial_domain(c),per_view=rows)
 out['results'].append(d);images.append(frames);print(arm,'3D',d['normalized_sym_RMS'],'IoU',d['held_mean_IoU'],'depth',d['held_depth_MAE_norm'],'hole false fill',d['held_source_hole_false_fill'],'domain',d['domain_diagnostic'],flush=True)
a,b=out['results'];out['gate']=dict(validation=False,held=bool(b['held_mean_IoU']>=a['held_mean_IoU']+.02 and b['normalized_sym_RMS']<=.9*a['normalized_sym_RMS']),accepted=False)
p=HERE/'held11-result.json';p.write_text(json.dumps(out,indent=2,allow_nan=False));print('receipt',sha(p),flush=True)
# all actual held views on one small source-vs-candidate overlay diagnostic.
tile=110;left=170;head=36;board=Image.new('RGB',(left+11*tile,head+3*tile),(23,27,33));draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',11)
draw.text((6,5),'PRIVATE cap held11 diagnostic (variable rejected validation): cyan missing, orange excess, white overlap',font=font,fill='white')
for j,(r,g,z) in enumerate(refs):
 u=g.copy()
 for ff in images:u|=ff[j][0]
 yy,xx=np.where(u);cx=(xx.min()+xx.max())/2;cy=(yy.min()+yy.max())/2;k=int(max(np.ptp(xx),np.ptp(yy))*1.05)+4;box=(int(cx-k/2),int(cy-k/2),int(cx-k/2)+k,int(cy-k/2)+k)
 draw.text((left+j*tile+3,20),f'{r["yaw_deg"]:+g}/{r["elevation_deg"]:+g}',font=font,fill='white')
 a=np.zeros((640,640,3),np.uint8);a[:]=[23,27,33];a[g]=[238,238,231];board.paste(Image.fromarray(a).crop(box).resize((tile,tile),Image.Resampling.NEAREST),(left+j*tile,head))
 for i,ff in enumerate(images,1):
  m=ff[j][0];a=np.zeros((640,640,3),np.uint8);a[:]=[23,27,33];a[m&g]=[238,238,231];a[g&~m]=[58,202,219];a[m&~g]=[234,129,67]
  board.paste(Image.fromarray(a).crop(box).resize((tile,tile),Image.Resampling.NEAREST),(left+j*tile,head+i*tile))
draw.text((6,head+tile//2),'actual cap mask',font=font,fill='white')
for i,r in enumerate(out['results'],1):
 y=head+i*tile+tile//2-12;draw.text((6,y),f'{r["arm"]} | 865V/1680T',font=font,fill='white');draw.text((6,y+15),f'IoU {r["held_mean_IoU"]:.3f} / RMS {r["normalized_sym_RMS"]:.4f}H',font=font,fill='white')
board.save(HERE/'private-cap-held11-comparison.jpg',quality=90)
