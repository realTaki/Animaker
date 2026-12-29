"""Source-only qualified fresh X predictions and independently mapped actual native
baseline/optional single physical candidate. Actual CPU geometry render, one eye
gauge for all views, native Y preserved; source horizontal diagnostic only."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera,raster,clay,visible_edges
from base.qa.posed_glb import PosedGLB,join
from base.fit.calibrated_measurements import projection_jacobian
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=json.loads((D/'results/native-preflight.json').read_text())
Q=json.loads((D/'prospective/results/face-qualification-frozen.json').read_text());T=json.loads((D/'prospective/results/fresh-horizontal-qualification.json').read_text())
old=json.loads((Path(__import__('os').environ['ANIMAKE_PILOT_Q1_SOURCE_WORK'])/'source-result.json').read_text())
srcEye=np.asarray(old['eyeOriginConditionalM']);nativeEye=np.asarray(P['nativeIrisNearAreaCentroidM']);k=P['nativeToSourceScale']
src=(Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK'])/'stage/pilot-motion.glb');models=[('existing motion WIP',src)]
if len(sys.argv)>2:models.append(('one local candidate',Path(sys.argv[2])))
actual=[];W=720;H0=1280;H=1500;scale=.45;pw=324;ch=540;gap=40
board=Image.new('RGB',(4*pw,(1+len(models))*(ch+gap)+105),'#eff1f5');d=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',22);small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15)
d.text((8,8),'Pilot · prospective actual source X observations and true native guide location',font=font,fill='#25364a')
d.text((8,34),'Red broad / purple fine source terminal, cyan frozen X-only estimate; magenta native broad terminal (true Y shown, not source-matched).',font=small,fill='#25364a')
d.text((8,54),'One actual native iris gauge across views. Source bust ends and full-role native Y differ; no vertical fit. Native clay/visible wire, actual same source camera.',font=small,fill='#25364a')
def xy(p):return (p[0]*scale,(p[1]-300)*scale)
for i,row in enumerate(Q['cameraNominal']['freshRows']):
 assert row['cameraGate'];f=row['frame'];q=row['camera'];C=Camera(q['target_m'],q['picture_height_m'],yaw=q['yaw_deg'],pitch=q['pitch_deg'],size=(1280,720));tar=next(a for a in T['nominal']['rows']if a['frame']==f)
 source=Image.new('RGB',(W,H),(231,233,236));im=Image.open(D/f'prospective/source/frame{f}.png').convert('RGB');source.paste(im,(0,0));source=source.crop((0,300,W,H)).resize((pw,ch),Image.Resampling.LANCZOS);sdr=ImageDraw.Draw(source)
 for key,color in [('near_temple_main_terminal','#ff303b'),('near_temple_fine_terminal','#9834e7')]:
  v=tar['targets'][key];p=xy(v['sourceXY']);xp=xy([v['frozenProjectionX'],v['sourceXY'][1]])
  sdr.ellipse((p[0]-5,p[1]-5,p[0]+5,p[1]+5),outline=color,width=3);sdr.line((xp[0],p[1]-11,xp[0],p[1]+11),fill='#03b8dc',width=3)
 for j,(label,path)in enumerate(models):
  g=PosedGLB(path);parts=g.parts();p0,F,ow=join(parts);one=np.repeat([not p.two_sided for p in parts],[len(p.triangles)for p in parts])
  # Extended raster retains exact prior source screen coordinates, displays native terminal even below source crop.
  ppm=C.size[0]/C.span*k;target=nativeEye+(C.target-srcEye)/k-C.axes[1]*(H-H0)/(2*ppm)
  N=Camera(target,H/ppm,yaw=C.yaw,pitch=C.pitch,size=(H,W));xyz=N(p0);hit,_,dep=raster(xyz,F,N.size,one_sided=one);cl=clay(p0,F,hit,N);wire=visible_edges(xyz,F,dep,.001);cl[wire]=[87,95,111]
  part=next(x for x in parts if x.name=='Hair.TempleCurtain.R/0');tip=part.points[P['nativeTerminalV']]
  pp=N(np.array([tip]))[0];nativeMapped=srcEye+k*(tip-nativeEye);targetCheck=projection_jacobian(C,nativeMapped)[0];assert np.max(abs(pp[:2]-targetCheck))<1e-7
  t=tar['targets']['near_temple_main_terminal']['sourceXY'];err=float(pp[0]-t[0]);actual.append({'model':label,'GLBSHA':sha(path),'frame':f,'nativeTipActualM':tip.tolist(),'nativeProjectedXY':[float(pp[0]),float(pp[1])],'actualSourceBroadXY':t,'nativeXErrorPx':err,'nativeYDifferencePxNotScored':float(pp[1]-t[1]),'nativeCamera':N.describe()})
  out=Image.fromarray(cl).crop((0,300,W,H)).resize((pw,ch),Image.Resampling.LANCZOS);dr=ImageDraw.Draw(out);z=xy(pp[:2]);dr.ellipse((z[0]-5,z[1]-5,z[0]+5,z[1]+5),outline='#f024d1',width=3)
  a=xy(t);dr.line((a[0],a[1]-12,a[0],a[1]+12),fill='#ff303b',width=3)
  # Native X-only comparison on source actual tip Y row, no fake native y.
  c=xy([pp[0],t[1]]);sdr.line((c[0],c[1]-12,c[0],c[1]+12),fill=('#f024d1'if j==0 else'#3a9d44'),width=3)
  y=105+(j+1)*(ch+gap)+gap;board.paste(out,(i*pw,y))
  d.text((i*pw+5,y-30),f'{label} · X error {err:+.1f}px',font=small,fill='#25364a')
 y=105+gap;board.paste(source,(i*pw,y));d.text((i*pw+5,y-31),f'f{f} | {q["yaw_deg"]:+.1f}° | source X only',font=small,fill='#25364a')
fname='actual-prospective-native-comparison.jpg'if len(models)==1 else'actual-local-edit-comparison.jpg'
board.save(D/'results'/fname,quality=92)
out={'actualBoardSHA':sha(D/'results'/fname),'rows':actual,'scope':'True source camera-role iris gauge, source-only X diagnostic and actual native clay/wire: native Y shown as prior, no source length match.'}
(D/'results'/('actual-native-geometry-projection.json'if len(models)==1 else'actual-local-candidate-projection.json')).write_text(json.dumps(out,indent=2)+'\n')
print(fname,out['actualBoardSHA'])
