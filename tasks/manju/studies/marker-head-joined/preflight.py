"""One preflight: immutable measured yaw receipt; source masks and fixed global train registration.
No shape fitting. Same clip, historically seen; holdout only this shape fit."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np
from scipy import ndimage as ndi
cv2.setNumThreads(1)
D=Path(__file__).resolve().parent
ROOT=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')
P=Path('/tmp/animake-pr7-review62.olJzFi/actual-manju-camera.npz')
VIDEO=ROOT/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='33786a8094ae96ea8c7c5a4bb3643dab238562bd0ad1f5a93351baa65976c4cf'
assert sha(VIDEO)=='3704afe9090198e4706e040338104d42416a4579e2a8ede9308501d397c630b6'
a=np.load(P); assert set(a.files)=={'frame','marks','sure'}
frames,yaw,sure=a['frame'],a['marks'],a['sure']
assert np.array_equal(frames,np.arange(237)) and yaw.shape==(237,) and sure.shape==(237,) and np.isfinite(yaw).all() and sure.dtype==np.bool_ and int(sure.sum())==166
seq=np.arange(0,237,5);half=len(seq)//2+1
train=seq[:half][sure[seq[:half]]];held=seq[half:][sure[seq[half:]]]
assert len(train)==21 and len(held)==13
# Additional reference images are diagnostics, not fit. Front/profile per old role
# are evaluated separately; untrusted mark yaws not represented as qualified.
historic=np.array([0,45,76,86,115,138,176,210])
wanted=set(train)|set(held)|set(historic)
cap=cv2.VideoCapture(str(VIDEO))
masks={}; rgbs={}
for i in range(max(wanted)+1):
 ok,im=cap.read(); assert ok,i
 if i not in wanted:continue
 im=im[40:840,60:680,::-1].copy()
 # Same pinned Q1 source background/foreground rule; 80 extra rows only for neck.
 # Match marker registration on its 720-row crop exactly.
 paper=np.median(np.concatenate([im[:720][:12].reshape(-1,3),im[:720,:6].reshape(-1,3)]),0)
 lab,n=ndi.label(np.abs(im-paper).max(2)>10);assert n>0
 m=ndi.binary_fill_holes(lab==1+int(np.argmax(ndi.sum(np.ones_like(lab,bool),lab,range(1,n+1)))))
 masks[i]=m;rgbs[i]=im
cap.release()
# Fixed common crown from train only; untrusted rear rows not used.
top=int(round(np.median([np.flatnonzero(masks[i].sum(1)>3)[0] for i in train])))
H=520;front=1.06*H;back=1.02*H;foot=1.08*H; chin=1.012*H
assert top+int(np.ceil(foot))+2<min(masks[k].shape[0] for k in train)
# Upper-cranium midpoint is an observable support interval center, not a landmark.
# One global harmonic alignment: fixed origin + rigid offset. Train only.
rows=np.arange(top+int(.22*H),top+int(.38*H))
mid=[];widths=[]
for k in train:
 m=masks[k][rows];assert m.any(1).all()
 L=m.argmax(1);R=m.shape[1]-m[:,::-1].argmax(1)
 mid.append(float(np.median((L+R)/2)));widths.append(float(np.median(R-L)))
t=np.radians(yaw[train]);X=np.c_[np.ones(len(t)),np.cos(t),-np.sin(t)]
coef=np.linalg.lstsq(X,mid,rcond=None)[0];axis,dx,cz=coef
fit_mid=X@coef
# x offset belongs to the fixed camera origin; z offset kept as latent geometry center.
# Export subtracts cz; world projection reintroduces the same single transform.
origin=lambda i:float(axis+dx*np.cos(np.radians(yaw[i])))
center=lambda i:float(origin(i)-cz*np.sin(np.radians(yaw[i])))
assert np.isfinite(coef).all() and np.linalg.matrix_rank(X)==3 and np.linalg.cond(X)<20
# Check all training actual neck rows and seed width using exact read_neck logic
# without invoking its optimizer.
yl=np.arange(int(min(front,back)-.2*H),int(max(front,back)))+.5
starts=[];seeds=[];neck_rows=[]
for k in train:
 m=masks[k][top:];L=np.where(m.any(1),m.argmax(1),np.nan)-origin(k);R=np.where(m.any(1),m.shape[1]-m[:,::-1].argmax(1),np.nan)-origin(k)
 e=np.array([L[int(yl[0]):int(yl[0])+len(yl)],R[int(yl[0]):int(yl[0])+len(yl)]])
 assert e.shape==(2,len(yl)) and np.isfinite(e).all() and np.all(e[1]>e[0])
 s=np.sin(np.radians(yaw[k]));faces=[s>.25,s<-.25]
 allow=np.array([(yl>chin)&(yl<front) if f else yl<back for f in faces]) & np.isfinite(e) & (np.abs(np.gradient(np.nan_to_num(e),axis=1))<.6)
 start=np.where([[s>.25],[s<-.25]],True,yl>back-.05*H)
 use=allow&start;starts.append(int(use.sum()))
 if abs(s)<.25:seeds.append({'frame':int(k),'half_width':float(np.diff(e[:,np.argmin(np.abs(yl-min(front,back)+3))])[0]/2)})
 neck_rows.append({'frame':int(k),'yaw':float(yaw[k]),'total_finite':int(np.isfinite(e).sum()),'initial_used':int(use.sum()),'front_face_initial_used':int(sum(use[j].sum() for j,f in enumerate(faces) if f)),'ranges':[[float(min(e[j])),float(max(e[j]))]for j in range(2)]})
# Seed and support qualification. No optimization hidden here.
assert seeds and all(np.isfinite(x['half_width']) and 0<x['half_width']<H/2 for x in seeds)
assert sum(starts)>200 and sum(row['front_face_initial_used'] for row in neck_rows)>20
# Source artifact record: save actual fit masks and original RGB camera crop
# only train+held and diagnostic frames, in one NPZ for deterministic replay.
# No new source generation. Held masks not passed to fitter.
D.joinpath('acquisition.npz').write_bytes(b'') if False else None
ids=np.array(sorted(wanted))
np.savez_compressed(D/'acquisition.npz',frames=ids,mask=np.stack([masks[i] for i in ids]),rgb=np.stack([rgbs[i] for i in ids]),yaw=yaw,trust=sure)
out={'scope':'Preflight only; same actual film, historically viewed; tracked yaw and qualification reused from independently replayed Q1/e5. No ground truth camera. No shape fit or held shape use in transforms. Fixed crown and global horizontal registration fit to upper skull support interval midpoints from train only. No source mirror correction or per-frame rotation/translation/scale. 72→74 splice excluded from track crossing by source receipt.',
'source_video_sha256':sha(VIDEO),'measured_camera_npz_sha256':sha(P),'acquisition_sha256':sha(D/'acquisition.npz'),'frame_split':{'train':[int(i)for i in train],'shape_only_held':[int(i)for i in held],'historic_diag':[int(i)for i in historic]},'height_px':H,'crown_common_raw_crop_y':top,'raw_crop_xyxy':[60,40,680,840], 'neck_limits_head_relative':{'front':front,'back':back,'foot':foot,'chin':chin},'global_alignment':{'axis':axis,'rigid_x_offset_px':dx,'surface_center_z_px':cz,'midpoint_train_rmse_px':float(np.sqrt(np.mean((np.array(mid)-fit_mid)**2))),'design_condition':float(np.linalg.cond(X)),'train_gold_crown_support_rows':[int(rows[0]),int(rows[-1])],'train_crowns':[int(np.flatnonzero(masks[i].sum(1)>3)[0])for i in train],'train_yaws':[float(yaw[i])for i in train]},'neck_support':{'seed_half_widths':seeds,'initial_used_total':sum(starts),'initial_front_used':sum(x['front_face_initial_used']for x in neck_rows),'rows':neck_rows},'qualification':'pass', 'camera_uncertainty_not_true_yaw':{'reported_166_trusted':int(sure.sum()),'q1e5_nominal_minus_marks_mean_abs_deg':6.8,'q1e5_nominal_minus_marks_max_abs_deg':16.0,'excluded_historical_untrusted':[int(i)for i in historic if not sure[i]]}}
(D/'preflight.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('neck_support',)},indent=2))
print('neck support',len(seeds),np.median([x['half_width']for x in seeds]),sum(starts),sum(row['front_face_initial_used'] for row in neck_rows))
