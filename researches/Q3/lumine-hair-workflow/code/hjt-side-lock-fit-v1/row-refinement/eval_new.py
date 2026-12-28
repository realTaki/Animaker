import sys
sys.path.insert(0,'..')
from fit_masks_only import model,I,raster
import numpy as np,json,hashlib
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock_sha=sha('frozen-row-controls.json');assert open('BEFORE_NEW_HELD_SHA256').read().split()[0]==lock_sha
rows=json.load(open('frozen-row-controls.json'));v1=json.load(open('../frozen-mask-only-controls.json'))
data=json.load(open('../data-receipt-private.json'));hcam=json.load(open('new_held_eval_only/camera-receipt.json'))
target=np.array(data['camera_target']);scale=data['pixel_scale_px_per_m'];FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);smallfont=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',11)
def sample(P,J,seed,n=10000):
 rng=np.random.default_rng(seed);tri=P[J];a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);r=rng.choice(len(J),n,p=a/a.sum());xy=rng.random((n,2));xy[xy.sum(1)>1]=1-xy[xy.sum(1)>1]
 return tri[r,0]+xy[:,0:1]*(tri[r,1]-tri[r,0])+xy[:,1:2]*(tri[r,2]-tri[r,0])
def metrics(q,center,H,truth,ref,origP,origI):
 p=model(np.asarray(q),False)*H+center
 A=sample(p,I,4125);B=truth
 d1,_=cKDTree(B).query(A);d2,_=cKDTree(A).query(B)
 cham=float(np.sqrt((np.mean(d1*d1)+np.mean(d2*d2))/2)/H)
 iou=[];dep=[];frames=[];inter_n=[]
 for a in ref:
  R=np.asarray(a['view_rotation_R']);z=raster(p-target,I,R,640,scale);m=np.isfinite(z);g=a['mask'];ii=m&g
  iou.append(float(ii.sum()/(m|g).sum()));dep.append(float(abs(z[ii]-a['depth'][ii]).mean()/H));frames.append(m);inter_n.append(int(ii.sum()))
 return dict(chamfer_RMSE_norm=cham,fit_to_source_mean_norm=float(np.mean(d1)/H),source_to_fit_mean_norm=float(np.mean(d2)/H),held_mean_IoU=float(np.mean(iou)),held_IoU=iou,held_mean_depth_MAE_norm=float(np.mean(dep)),held_depth_MAE_norm=dep,held_intersection_pixels=inter_n),frames
def overlay(m,g):
 a=np.zeros((640,640,3),dtype=np.uint8)+[23,27,33];a[m&g]=[239,239,232];a[g&~m]=[58,202,219];a[m&~g]=[234,129,67];return a.astype(np.uint8)
results=dict(row_controls_sha=lock_sha,previous_fit_controls_sha=sha('../frozen-mask-only-controls.json'),new_held_camera_sha=sha('new_held_eval_only/camera-receipt.json'),actual_source_receipt_sha=sha('../data-receipt-private.json'),scope='Frozen row selection uses ONLY two previously observed elevated validation masks; new 8 cameras never used for fit or selection. Actual game source held geometry for scoring only. Same two hair-islands not independent characters.',runs=[],decisions=[])
boards=[]
for item in rows['runs']:
 lock=item['part'];rec=data['locks'][lock];H=rec['height'];center=np.array(rec['center']);p=np.load(f'../evaluation_only/{lock}/truth_surface_only.npz');truth=sample(p['P'],p['I'],4126)
 refnew=[]
 for a in hcam[lock]:
  d=np.load(Path('new_held_eval_only')/lock/a['file']);refnew.append(dict(**a,mask=d['mask'],depth=d['depth']))
 refold=[]
 for j,a in enumerate(rec['held']):
  d=np.load(Path('../evaluation_only')/lock/f'{j:02d}-held.npz');refold.append(dict(**a,mask=d['mask'],depth=d['depth']))
 vv=[r for r in v1['runs'] if r['part']==lock]
 fits=[('init cardinal-mask',item['initial'])]+[(r['arm'],r['controls']) for r in vv]+[('row-fit selected',item['selected'])]
 b=[]
 for name,q in fits:
  m,fr=metrics(q,center,H,truth,refnew,p['P'],p['I'])
  old,_=metrics(q,center,H,truth,refold,p['P'],p['I'])
  m.update(dict(part=lock,arm=name,retrospective_held9_mean_IoU=old['held_mean_IoU'],retrospective_held9_mean_depth_MAE=old['held_mean_depth_MAE_norm'],source_triangles=len(p['I']),candidate_triangles=len(I)))
  results['runs'].append(m);b.append((name,m,fr));print(lock,name,'3D',round(m['chamfer_RMSE_norm'],6),'new IoU',round(m['held_mean_IoU'],5),'new depth',round(m['held_mean_depth_MAE_norm'],5),'old IoU',round(m['retrospective_held9_mean_IoU'],5),flush=True)
 init=b[0][1];new=b[-1][1]
 results['decisions'].append(dict(part=lock,selected_lambda=item['lambda_selected'],validation_scores=item['validation_scores'],disjoint_rows=item['source_disjoint_rows'],chamfer_rel_change=(new['chamfer_RMSE_norm']/init['chamfer_RMSE_norm']-1),held_new_IoU_delta=new['held_mean_IoU']-init['held_mean_IoU'],pass_gate=bool(new['chamfer_RMSE_norm']<=.9*init['chamfer_RMSE_norm'] and new['held_mean_IoU']>=init['held_mean_IoU']+.02)))
 # board actual reference + all 5 matched arms, all 8 new held views (no cherry picking).
 tile=156;left=220;head=44;top=42
 panel=Image.new('RGB',(left+len(refnew)*tile,head+6*tile),(23,27,33));dr=ImageDraw.Draw(panel)
 dr.text((8,5),f'{lock} private source | new held masks | 385V/756T candidate (source {len(p["I"])} T)',font=FONT,fill='white')
 dr.text((8,23),'white overlap, cyan missing, orange excess',font=smallfont,fill=(190,210,224))
 for j,r in enumerate(refnew):
  g=r['mask'];union=g.copy()
  for name,m,fr in b:union|=fr[j]
  yy,xx=np.where(union);cx=(xx.min()+xx.max())/2;cy=(yy.min()+yy.max())/2
  sz=int(max(xx.ptp() if hasattr(xx,'ptp') else np.ptp(xx),yy.ptp() if hasattr(yy,'ptp') else np.ptp(yy))*1.035)+4
  x0=int(max(0,cx-sz/2));y0=int(max(0,cy-sz/2));x1=min(640,x0+sz);y1=min(640,y0+sz)
  # title at bottom of header; enough for all masks.
  dr.text((left+j*tile+3,22),f'{r["yaw_deg"]:+g}° / {r["elevation_deg"]:+g}°',font=FONT,fill='white')
  im=Image.fromarray(np.where(g[...,None],np.array([238,238,231],np.uint8),np.array([23,27,33],np.uint8))).crop((x0,y0,x1,y1)).resize((tile,tile),Image.Resampling.NEAREST)
  panel.paste(im,(left+j*tile,head))
  for i,(name,m,fr) in enumerate(b):
   im=Image.fromarray(overlay(fr[j],g)).crop((x0,y0,x1,y1)).resize((tile,tile),Image.Resampling.NEAREST);panel.paste(im,(left+j*tile,head+(i+1)*tile))
  if j==0:
   dr.text((8,head+tile//2),'actual visible source',font=FONT,fill='white')
   for i,(name,m,fr) in enumerate(b):
    y=head+(i+1)*tile+tile//2-17
    dr.text((8,y),name.replace('_',' '),font=FONT,fill=(236,239,242))
    dr.text((8,y+19),f'IoU {m["held_mean_IoU"]:.3f} | 3D {m["chamfer_RMSE_norm"]:.4f}H',font=smallfont,fill=(185,206,219))
 panel.save(f'{lock}-new-held-board.jpg',quality=92);boards.append(panel)
combo=Image.new('RGB',(boards[0].width,sum(x.height for x in boards)),(23,27,33))
y=0
for p in boards:combo.paste(p,(0,y));y+=p.height
combo.save('two-lock-private-held-comparison.jpg',quality=90)
Path('new-held-result.json').write_text(json.dumps(results,indent=2,allow_nan=False))
print('DECISIONS',json.dumps(results['decisions'],indent=2));print('RECEIPT',sha('new-held-result.json'))
