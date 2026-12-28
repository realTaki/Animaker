from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations';W,H=295,374;A=[0,45,90,180,-90,-45];HF=[239,299,319,379,419,439];BF=[479,539,559,599,659,679];ids=['G21','G30'];raw={i:Image.open(D/f'actual-{i}-crossing.png').convert('RGB')for i in ids};sc=json.loads((D/'G21-G28-G30-side-corridor-receipt.json').read_text());actual={i:json.loads((D/f'geometry-audit-{i}.json').read_text())['summary']for i in ids};vv={i:json.loads((D/f'visible-crossing-map-{i}.json').read_text())['summary']for i in ids};r=json.loads((D/'G21-G30-source-geometry-measurements.json').read_text());met={m['candidate']:m for m in r['rows']};ct={i:json.loads((D/f'{i}-crossing-contour-receipt.json').read_text())['rows']for i in ids}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for i in ids:
 log=(D/f'capture-{i}-crossing-receipt.log').read_text();assert sha(D/f'actual-{i}-crossing.png')in log and sha(D/f'willow-segmented-{i}-fixed-pigment.glb')in log
font=lambda n,b=False:ImageFont.truetype(f'/usr/share/fonts/truetype/liberation/LiberationSans-{"Bold"if b else"Regular"}.ttf',n)
B=Image.new('RGB',(W*6,138+6*404),(31,37,49));d=ImageDraw.Draw(B);d.text((13,7),'WILLOW G21 → G30 | SOURCE FRONT / REAR FEATHERS + CURVED TIPS',font=font(29,True),fill='white');d.text((13,44),'25 → 27 closed clumps; 17,712 → 18,216 triangles. Strict hair/hair88→88 | near-visible88→88 | self18→18 | head0→0.',font=font(19),fill=(218,230,242));d.text((13,76),'Actual side source recall +90° .8998→.9071 / −90° .9587→.9670; rear lower IoU .83381→.83360. Near-eye visibility retained.',font=font(19),fill=(212,224,235));d.text((13,106),'Original stock geometry/camera/head fixed for fair comparison. Generated source yaw and body pose nominal only. Still art WIP.',font=font(17),fill=(190,205,220))
for j,(yaw,hf,bf)in enumerate(zip(A,HF,BF)):
 x=j*W
 for k,label in enumerate(['SOURCE HEAD','G21 STOCK COLOR','G30 STOCK COLOR','SOURCE BODY CROP','G21 FULL CLAY','G30 FULL CLAY']):
  y=138+k*404;t=f'{label} | {yaw:+}°'
  if k==0:im=Image.open(O/f'head-f{hf:03}-crop.png').resize((W,H),Image.Resampling.LANCZOS);t+=f' f{hf}'
  elif k==3:
   src=Image.open(O/f'body-f{bf:03}-crop.png').convert('RGB');scale=H/.92*.002;im=Image.new('RGB',(W,H),(210,210,208));src=src.resize((round(src.width*scale),round(src.height*scale)),Image.Resampling.LANCZOS);im.paste(src,(round(W/2-230*scale),round(H/2-(1.789-1.475)*H/.92-53*scale)));t+=f' f{bf}'
  else:
   i='G21'if'G21'in label else'G30';rr=0 if k<3 else 2;im=raw[i].crop((x,rr*H,x+W,(rr+1)*H))
  d.text((x+4,y+4),t,font=font(16,True),fill='white');B.paste(im,(x,y+30))
p=D/'G21-G30-source-stock-complete-compare.jpg';B.save(p,quality=92,optimize=True)
C=Image.new('RGB',(1380,1235),(31,37,49));d=ImageDraw.Draw(C);d.text((13,10),'ACTUAL SOURCE SIDE CORRIDOR — MISSING HAIR (RED) / OUTSIDE TARGET (BLUE)',font=font(25,True),fill='white');d.text((13,44),'F559/+90 and F659/−90 have different generated waves; compare their separately observed long hair masks using one nominal head scale.',font=font(15),fill=(205,218,230))
for k,f in enumerate([559,659]):
 y=75+k*575;a=Image.open(O/f'body-f{f:03}-crop.png').convert('RGB');dr=ImageDraw.Draw(a);ob=sc['observations'][str(f)];dr.line([tuple(t)for t in ob['polygon']+[ob['polygon'][0]]],fill=(31,197,209),width=2);d.text((7,y+4),f'SOURCE f{f} | region measured',font=font(19,True),fill='white');C.paste(a,(0,y+30))
 for j,i in enumerate(ids):
  x=(j+1)*460;z=next(t for t in sc['rows']if t['id']==i and t['source_frame']==f);b=Image.open(D/f'{i}-side-{f}-coverage.png').resize((402,510));C.paste(b,(x+29,y+30));d.text((x+7,y+4),f'{i} | target support {z["target_support_overlap"]:.3f}',font=font(20,True),fill='white')
q=D/'G21-G30-side-corridor-coverage.jpg';C.save(q,quality=92,optimize=True)
rec={'actual_source_video_sha256':'e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b','same_fixed_original_head_sha256':'9f00bc44787c7827f49b922abb562a15ff1010ab4c1828abe4e4c19177bea247','comparison_glb':{i:sha(D/f'willow-segmented-{i}-fixed-pigment.glb')for i in ids},'actual_screenshot_sha256':{i:sha(D/f'actual-{i}-crossing.png')for i in ids},'geometry':actual,'visibility':vv,'source_geometry':met,'source_side_rows':[t for t in sc['rows']if t['id']in ids],'nominal_close_contour':ct,'actual_board_sha256':sha(p),'side_corridor_board_sha256':sha(q),'limits':'Actual short central rear feather and lower S-curl, narrow front secondary wisp, source-directed curved terminals. G30 retains all baseline strict/near-visible/self/head counts and eye visibility. Side source support improves; lower rear IoU essentially unchanged. Current source art still more gentle/varied, visible broad lower panels; no art, rigging or body acceptance.'};(D/'G21-G30-feather-tips-comparison-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(p,sha(p),q,sha(q))
