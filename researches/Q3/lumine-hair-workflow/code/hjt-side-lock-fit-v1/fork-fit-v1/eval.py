"""Post-freeze only; known source shapes, held depth and masks are eval-only."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent
sys.path.insert(0,str(PARENT))
from fit_masks_only import raster
import hashlib,json,time
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fp=HERE/'frozen-candidates.json';locked=sha(fp);assert (HERE/'BEFORE_HELD_SHA256').read_text().split()[0]==locked
frozen=json.load(open(fp));assert all(sha(HERE/'candidate_only'/p)==v for p,v in frozen['candidate_sha256'].items())
data=json.load(open(PARENT/'data-receipt-private.json'));helddir=PARENT/'row-refinement/new_held_eval_only';hc=json.load(open(helddir/'camera-receipt.json'));target=np.array(data['camera_target']);scale=data['pixel_scale_px_per_m']
def sample(P,I,seed,n=10000):
 rng=np.random.default_rng(seed);tri=P[I];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);r=rng.choice(len(I),n,p=a/a.sum());xy=rng.random((n,2));xy[xy.sum(1)>1]=1-xy[xy.sum(1)>1]
 return tri[r,0]+xy[:,0:1]*(tri[r,1]-tri[r,0])+xy[:,1:2]*(tri[r,2]-tri[r,0])
def sym(A,B,H):
 d1,_=cKDTree(B).query(A);d2,_=cKDTree(A).query(B);return float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)/H)
def tails(depth,mask,R,zsplit):
 yy,xx=np.where(mask);z=target[2]+(xx+.5-320)/scale*R[0,2]+(320-yy-.5)/scale*R[1,2]+depth[yy,xx]*R[2,2]
 m=np.zeros_like(mask);m[yy[z<=zsplit],xx[z<=zsplit]]=1;return m
def score(P,I,B,H,views,zsplit):
 A=sample(P,I,4125);A2=A[A[:,2]<=zsplit];B2=B[B[:,2]<=zsplit];rr=[];frames=[]
 for r,d in views:
  R=np.array(r['view_rotation_R']);z=raster(P-target,I,R,640,scale);m=np.isfinite(z);g=d['mask'];ii=m&g;source_tail=tails(d['depth'],g,R,zsplit);pred_tail=tails(z,m,R,zsplit)
  rr.append(dict(yaw=r['yaw_deg'],elev=r['elevation_deg'],iou=float(ii.sum()/(m|g).sum()),depth_MAE_norm=float(np.mean(abs(z[ii]-d['depth'][ii]))/H),tail_iou=float((source_tail&pred_tail).sum()/(source_tail|pred_tail).sum()),tail_missing_px=int((source_tail&~pred_tail).sum()),tail_extra_px=int((pred_tail&~source_tail).sum())))
  frames.append((m,g))
 return dict(V=len(P),T=len(I),chamfer_RMSE_norm=sym(A,B,H),tail_chamfer_RMSE_norm=sym(A2,B2,H),held_mean_IoU=float(np.mean([r['iou'] for r in rr])),held_depth_MAE_norm=float(np.mean([r['depth_MAE_norm'] for r in rr])),held_tail_IoU=float(np.mean([r['tail_iou'] for r in rr])),tail_missing_px=int(sum(r['tail_missing_px'] for r in rr)),tail_extra_px=int(sum(r['tail_extra_px'] for r in rr)),per_view=rr),frames
res=dict(scope='Same prior held8 already observed by previous project phases, retrospective diagnostic. Source geometry only read after candidate freeze. No optimization or source copying.',frozen_sha256=locked,held_camera_receipt_sha256=sha(helddir/'camera-receipt.json'),parts=[])
panels=[]
for item in frozen['parts']:
 part=item['part'];rec=data['locks'][part];H=rec['height'];center=np.array(rec['center']);f=np.load(PARENT/'evaluation_only'/part/'truth_surface_only.npz');B=sample(f['P'],f['I'],4126);K=.6033333333333333 if not item['branch_admitted'] else item['settings']['t0'];zsplit=center[2]+H*(.5-K)
 vv=[(r,np.load(helddir/part/r['file'])) for r in hc[part]]
 out=dict(part=part,source_triangles=len(f['I']),branch_admitted=item['branch_admitted'],runs=[])
 arms=['baseline','connected','branch'] if item['branch_admitted'] else ['baseline'];frames=[]
 for arm in arms:
  b=np.load(HERE/'candidate_only'/f'{part}-{arm}.npz');s,fr=score(b['P'],b['I'],B,H,vv,zsplit);s['arm']=arm;out['runs'].append(s);frames.append(fr)
  print(part,arm,'mesh',s['V'],s['T'],'3D',round(s['chamfer_RMSE_norm'],6),'held',round(s['held_mean_IoU'],5),'depth',round(s['held_depth_MAE_norm'],6),'tail',round(s['held_tail_IoU'],5),'tail3D',round(s['tail_chamfer_RMSE_norm'],6),flush=True)
 if item['branch_admitted']:
  b,c,br=out['runs']
  out['decisions']=dict(branch_validation_pass=item['branch_validation_admission'],branch_held_gate=bool(br['held_mean_IoU']>=b['held_mean_IoU']+.02 and br['chamfer_RMSE_norm']<=b['chamfer_RMSE_norm']*.9 and br['held_mean_IoU']>=c['held_mean_IoU'] and br['chamfer_RMSE_norm']<=c['chamfer_RMSE_norm']),connected_held_gate=bool(c['held_mean_IoU']>=b['held_mean_IoU']+.02 and c['chamfer_RMSE_norm']<=b['chamfer_RMSE_norm']*.9),branch_final='rejected at validation; held diagnostic only')
  # One compact diagnostic image, all eight matched held views, not source geometry.
  tile=140;left=200;head=48;board=Image.new('RGB',(left+8*tile,head+4*tile),(23,27,33));draw=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
  draw.text((7,7),'PRIVATE matched held8 retrospective | actual masks, white overlap / cyan missing / orange excess',fill='white',font=font)
  for j,(r,d) in enumerate(vv):
   g=d['mask'];u=g.copy()
   for ff in frames:u|=ff[j][0]
   ys,xs=np.where(u);cx=(xs.min()+xs.max())/2;cy=(ys.min()+ys.max())/2;k=int(max(np.ptp(xs),np.ptp(ys))*1.04)+4;box=(int(cx-k/2),int(cy-k/2),int(cx-k/2)+k,int(cy-k/2)+k)
   draw.text((left+j*tile+3,25),f'{r["yaw_deg"]:+g}/{r["elevation_deg"]:+g}',fill='white',font=font)
   a=np.zeros((640,640,3),np.uint8)+[23,27,33];a[g]=[238,238,231];board.paste(Image.fromarray(a.astype(np.uint8)).crop(box).resize((tile,tile),Image.Resampling.NEAREST),(left+j*tile,head))
   for row,ff in enumerate(frames,1):
    m=ff[j][0];a=np.zeros((640,640,3),np.uint8)+[23,27,33];a[m&g]=[238,238,231];a[g&~m]=[58,202,219];a[m&~g]=[234,129,67]
    board.paste(Image.fromarray(a.astype(np.uint8)).crop(box).resize((tile,tile),Image.Resampling.NEAREST),(left+j*tile,head+row*tile))
  draw.text((5,head+tile//2),'actual source mask',fill='white',font=font)
  for i,s in enumerate(out['runs'],1):
   y=head+i*tile+tile//2-12
   draw.text((5,y),f'{s["arm"]} | {s["V"]}V/{s["T"]}T',fill='white',font=font)
   draw.text((5,y+15),f'IoU {s["held_mean_IoU"]:.4f} / tail {s["held_tail_IoU"]:.4f}',fill='white',font=font)
   draw.text((5,y+30),f'RMS {s["chamfer_RMSE_norm"]:.5f} H',fill='white',font=font)
  board.save(HERE/'private-fork-comparison.jpg',quality=93)
 res['parts'].append(out)
p=HERE/'retrospective-held8-result.json';p.write_text(json.dumps(res,indent=2,allow_nan=False));print('result sha',sha(p),flush=True)
