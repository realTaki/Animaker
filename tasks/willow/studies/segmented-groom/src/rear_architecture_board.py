from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
import numpy as np
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations';W,H=295,374;A=[0,45,90,180,-90,-45];head_f=[239,299,319,379,419,439];body_f=[479,539,559,599,659,679];ids=['G14','G18'];raw={i:Image.open(D/f'actual-{i}-crossing.png').convert('RGB')for i in ids};aud={i:json.loads((D/f'geometry-audit-{i}.json').read_text())['summary']for i in ids};met=json.loads((D/'G14-G18-source-geometry-measurements.json').read_text());m={r['candidate']:r for r in met['rows']};vis={i:json.loads((D/f'visible-crossing-map-{i}.json').read_text())['summary']for i in ids};ct={i:json.loads((D/f'{i}-crossing-contour-receipt.json').read_text())['rows']for i in ids}
for i in ids:
 log=(D/f'capture-{i}-crossing-receipt.log').read_text();assert hashlib.sha256((D/f'actual-{i}-crossing.png').read_bytes()).hexdigest() in log and hashlib.sha256((D/f'willow-segmented-{i}-fixed-pigment.glb').read_bytes()).hexdigest()in log
font=lambda n,b=False:ImageFont.truetype(f'/usr/share/fonts/truetype/liberation/LiberationSans-{"Bold"if b else"Regular"}.ttf',n)
B=Image.new('RGB',(W*6,140+6*404),(31,37,49));d=ImageDraw.Draw(B);d.text((14,8),'WILLOW G14 → G18 | REAL SOURCE REAR WAVES + TEMPLE / EYE CLEARANCE',font=font(29,True),fill='white');d.text((14,45),'Actual 23 closed clumps; 15,720 → 16,560 triangles. Hair/hair 312 → 88 | self 31 → 18 | hair/head 0 → 0.',font=font(20),fill=(218,230,242));d.text((14,77),'Independent +90° near-iris coverage 78/246 → 246/246 px. Nominal F599 lower rear mask IoU .8047 → .8205.',font=font(19),fill=(212,224,235));d.text((14,108),'Same exact stock camera + head/pigment. Source pose/yaw are not calibrated; shape still provisional (positive profile outer contour worse).',font=font(17),fill=(190,205,220))
for j,(yaw,hf,bf)in enumerate(zip(A,head_f,body_f)):
 x=j*W
 for k,label in enumerate(['SOURCE HEAD','G14 STOCK COLOR','G18 STOCK COLOR','SOURCE BODY CROP','G14 FULL CLAY','G18 FULL CLAY']):
  y=140+k*404;t=f'{label} | {yaw:+}°';
  if k==0:im=Image.open(O/f'head-f{hf:03}-crop.png').resize((W,H),Image.Resampling.LANCZOS);t+=f' f{hf}'
  elif k==3:
   src=Image.open(O/f'body-f{bf:03}-crop.png').convert('RGB');sc=H/.92*.002;im=Image.new('RGB',(W,H),(210,210,208));sz=(round(src.width*sc),round(src.height*sc));src=src.resize(sz,Image.Resampling.LANCZOS);im.paste(src,(round(W/2-230*sc),round(H/2-(1.789-1.475)*H/.92-53*sc)));t+=f' f{bf}'
  else:
   i='G14' if 'G14' in label else'G18';row=0 if k<3 else 2;im=raw[i].crop((x,H*row,x+W,H*(row+1)))
  d.text((x+6,y+4),t,font=font(16,True),fill='white');B.paste(im,(x,y+30))
p=D/'G14-G18-source-stock-complete-compare.jpg';B.save(p,quality=92,optimize=True)
# Source-derived rail plan and actual rear occupancy overlays, no source mesh.
A=Image.new('RGB',(4*460,630),(31,37,49));d=ImageDraw.Draw(A);d.text((13,8),'WILLOW — SOURCE REAR RAILS, SIDE DEPTH, AND REAL PROJECTION COVERAGE',font=font(25,True),fill='white');d.text((13,39),'F599 and F559 actual source frames. Guide lines are observed design constraints, not camera-calibrated 3D truth. Red missing / blue extra.',font=font(16),fill=(198,210,226));
a=Image.open(O/'body-f599-crop.png').convert('RGB');z=ImageDraw.Draw(a);author=json.loads((D/'groom-G18-authoring.json').read_text())['parts'];palette=['#f04c62','#149cb7','#2a9960','#da9241','#8370e2','#cf5f12','#186ec8','#a43d9a'];k=0
for r in author:
 if 'actual_rear_source_frame' in r:
  left=r['source_left_rail_px'];right=r['source_right_rail_px']
 elif 'actual_source_left_px' in r:left=r['actual_source_left_px'];right=r['actual_source_right_px']
 else:continue
 col=palette[k];k+=1
 for pts in [left,right]:z.line([tuple(p)for p in pts],fill=col,width=2)
 z.ellipse((left[-1][0]-3,left[-1][1]-3,left[-1][0]+3,left[-1][1]+3),fill=col)
 z.text((left[-1][0]+3,left[-1][1]-7),r['name'].split()[0],font=font(13,True),fill=col)
d.text((8,72),'SOURCE REAR RAILS | f599',font=font(19,True),fill='white');A.paste(a,(0,100))
b=Image.open(O/'body-f559-crop.png').convert('RGB');q=ImageDraw.Draw(b);ys=np.array([1.075,1.12,1.18,1.24,1.30,1.36,1.42,1.48,1.54,1.60,1.65]);zs=np.array([-.182,-.201,-.235,-.263,-.269,-.249,-.217,-.193,-.170,-.148,-.125]);pts=np.c_[155+(.1333563-zs)/.002,166+(1.566906-ys)/.002];q.line([tuple(x)for x in pts],fill='#00b8d9',width=3)
for x,y in pts:q.ellipse((x-3,y-3,x+3,y+3),fill='#00b8d9')
d.text((468,72),'SOURCE SIDE DEPTH | f559',font=font(19,True),fill='white');A.paste(b,(460,100))
for j,i in enumerate(ids):
 x=(j+2)*460;g=Image.open(D/f'{i}-rear-source-mask-comparison.png').resize((418,530),Image.Resampling.LANCZOS);d.text((x+5,72),f'{i} REAR | lower IoU {m[i]["rear_nominal_source_silhouette"]["lower_iou"]:.4f}',font=font(19,True),fill='white');A.paste(g,(x+21,100))
q=D/'G14-G18-source-rails-rear-coverage.jpg';A.save(q,quality=92,optimize=True)
rec={'actual_source_video_sha256':'e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b','actual_views_deg':[0,45,90,180,-90,-45],'source_head_frames':head_f,'source_body_frames':body_f,'models':{i:{'glb_sha256':hashlib.sha256((D/f'willow-segmented-{i}-fixed-pigment.glb').read_bytes()).hexdigest(),'screenshot_sha256':hashlib.sha256((D/f'actual-{i}-crossing.png').read_bytes()).hexdigest(),'geometry_audit':aud[i],'visible_crossing_audit':vis[i],'source_contour':ct[i],'source_geometry_metrics':m[i]}for i in ids},'actual_board_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_rail_board_sha256':hashlib.sha256(q.read_bytes()).hexdigest(),'measured_limits':'Not art accepted. Near iris improved but positive 90-degree outer line MAE grows 4.09→12.82 px, as rear source close/full inputs differ and added side depth overshoots that close outline. Lower rear mask improves under nominal registration. Self18 and near-visible88, incl28 intentional cowlick attachment witnesses (not removed). Full physical/visual benchmark remains open.'};(D/'G14-G18-architecture-comparison-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(p,rec['actual_board_sha256'],q,rec['source_rail_board_sha256'])
