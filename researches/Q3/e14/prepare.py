from pathlib import Path
import json,hashlib,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;E=Path(os.environ['ANIMAKE_E13_REPLAY']).resolve(strict=True);src=(E/'audit.py').read_text();ns={'__file__':str(E/'audit.py')};exec(compile(src.split('# Actual source-visible charts')[0],str(E/'audit.py'),'exec'),ns)
from render_views import Camera,raster,clay
AP,AT,al=ns['AP'],ns['AT'],ns['al'];assert len(AT)==9647
assert ns['rawsha']=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
S=512;target=(AP.min(0)+AP.max(0))/2;span=float(np.ptp(AP,axis=0).max())*1.25
train=[(0,0),(45,0),(90,0),(-45,0),(-90,0),(180,0)];held=[(22.5,0),(67.5,0),(135,0),(-22.5,0),(-67.5,0),(-135,0),(0,25),(90,25),(180,25),(-67.5,-20)]
source_groups=[1,15,16,17,18,19,20];terra=np.full(len(AT),8,np.uint8)
for i,g in enumerate(source_groups,1):terra[al[2]==g-1]=i
truth=[];cams=[];sheet=Image.new('RGB',(1536,1024),'white');D=ImageDraw.Draw(sheet);F=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',18)
labels=['FRONT 0°','+45°','+90°','−45°','−90°','BACK 180°']
for i,(yaw,pitch) in enumerate(train+held):
 cam=Camera(target,span,yaw,pitch,(S,S));xyz=cam(AP);hit,bar,depth=raster(xyz,AT,cam.size,one_sided=False);M=hit>=0;im=clay(AP,AT,hit,cam);lbl=np.zeros((S,S),np.uint8);lbl[M]=terra[hit[M]];assert not M[:32].any()
 # Exact neutral same-source raster, no ID colors or source mesh; white exterior, material-free actual geometry.
 im[~M]=255;gray=np.clip(im[:,:,0].astype(float)*.72+30,0,224).astype(np.uint8);im[M]=np.stack([gray[M]]*3,-1)
 if i<6:
  y,x=divmod(i,3);sheet.paste(Image.fromarray(im),(x*S,y*S));D.text((x*S+12,y*S+8),labels[i],font=F,fill='#242424')
 truth.append(lbl);cams.append(cam.describe())
sheet.save(H/'native-train-sheet.png',optimize=True)
truth=np.asarray(truth);(H/'private').mkdir(exist_ok=True,mode=0o700);np.savez_compressed(H/'private'/'native-visible-truth.npz',train=truth[:6],held=truth[6:],train_mask=truth[:6]>0,held_mask=truth[6:]>0)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
vis=np.stack([np.bincount(l.ravel(),minlength=9) for l in truth]);assert np.all((vis[:6,1:8]>=200).sum(0)>=2)
out={'source_fbx_sha256':ns['rawsha'],'source_audit_sha256':sha(E/'fine-result.json'),'source_group_ids':source_groups,'source_triangle_counts':[int((terra==i).sum()) for i in range(1,9)],'source_triangle_total':len(AT),'axes':'native +Z front; camera positive yaw left, front +X screen right','target_m':target.tolist(),'span_m':span,'grid_size':96,'train_cameras':cams[:6],'held_cameras':cams[6:],'visible_pixels_train_per_label0to8':vis[:6].tolist(),'visible_pixels_held_per_label0to8':vis[6:].tolist(),'native_train_sheet_sha256':sha(H/'native-train-sheet.png'),'private_truth_sha256':sha(H/'private'/'native-visible-truth.npz')}
(H/'camera.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps({'input':out['native_train_sheet_sha256'],'camera':sha(H/'camera.json'),'truth':out['private_truth_sha256'],'pixel_counts_per_train':vis[:6,1:8].tolist(),'target':out['target_m'],'span':span,'source_counts':out['source_triangle_counts']},indent=2))
