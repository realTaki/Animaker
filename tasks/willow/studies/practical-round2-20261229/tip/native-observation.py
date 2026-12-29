import sys,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy.interpolate import PchipInterpolator
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));from posed_glb import PosedGLB;from render_views import Camera,draw
A=D/'sleeve/willow-v6b.glb';m=PosedGLB(A);allp={p.name:p for p in m.parts()}
C=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'));ct=json.load(open(C));cc={int(f):Camera(x['target_m'],x['picture_height_m'],x['yaw_deg'],x['pitch_deg'],size=(x['pixels'][1],x['pixels'][0]))for f,x in ct['cameras'].items()};obs=ct['local_terminal_guide']['observed_polyline_by_frame']
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0';hook=allp[name]
mesh=next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json')) if x['name']=='Cheek curl | viewer-right flared hook')
P=np.array(mesh['positions'],dtype='f4').astype(float);assert np.max(np.abs(P-hook.points))<2e-8;P=hook.points.copy();t=np.array(mesh['railStations']);rings=P[:len(t)*8].reshape(-1,8,3)
center=(rings[:,0]+rings[:,4])/2
# Project actual native semantic candidate curve traces: front surface interior column and edge,
# never assume an existing authored crease line (source is apparent ink).
pts=np.array(obs['239']);cam=cc[239]
def pathdist(a,b):
 v=np.diff(b,axis=0);r=a[:,None,:]-b[:-1][None,:,:];d=np.clip(np.sum(r*v,2)/np.maximum(np.sum(v*v,1),1e-12),0,1);return np.linalg.norm(r-d[...,None]*v,axis=2).min(1)
def arclen(p,n=40):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];u=np.linspace(0,d[-1],n);return np.c_[[np.interp(u,d,p[:,i])for i in range(p.shape[1])]].T
def score(a,b):
 aa=arclen(a);bb=arclen(b);v=np.r_[pathdist(aa,b),pathdist(bb,a)];return float(np.sqrt(np.mean(v*v))),float(np.max(v))
def curve(col):
 q=rings[:,col].copy() if col is not None else center.copy()
 q[-1]=center[-1]
 return q
s=[]
for col in [0,1,2,3,4,5,6,7,None]:
 q=curve(col);x=cam(q)[:,:2]
 dts=np.linspace(.5,.85,71);best=None
 for t0 in dts:
  ts=np.linspace(t0,1,100);y=np.stack([np.interp(ts,t,x[:,i])for i in range(2)],axis=-1)
  err=score(y,pts);start=float(np.linalg.norm(y[0]-pts[0]))
  val=err[0]+.15*start
  if best is None or val<best['val']:best={'col':col,'start_t':float(t0),'rms_px':err[0],'max_px':err[1],'start_px':start,'val':val}
 s.append(best)
s.sort(key=lambda r:r["val"]);candidates=s.copy();print(json.dumps(s,indent=2))
# Front pose relative pupil: source gauge existing, compare actual pupil bounding center each native eye.
eye=[]
for x in ['eye.L/0','eye.R/0']:
 a=allp[x];eye.append({'name':x,'mean_m':a.points.mean(0).tolist(),'bbox_midpoint_m':((a.points.max(0)+a.points.min(0))/2).tolist()})
print('native eye centers',eye)
# Native actual mask and local render of all physical pieces; overlay only identified hook traces.
body=list(allp.values());D0=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}'));fnt=lambda n:ImageFont.load_default(size=n)
board=Image.new('RGB',(4*390,2*300+65),'#f7f4ee');d=ImageDraw.Draw(board);d.text((12,5),'Willow | actual source / current same-camera hook traces',font=fnt(23),fill='#203648');d.text((12,36),'Source visible curve orange; native actual interior chart column cyan, native edge magenta/green. No crease identity presumed.',font=fnt(13),fill='#203648')
cols=[239,269,289,299,309,319,329]
for j,f in enumerate(cols):
 c=cc[f];x=np.asarray(obs[str(f)],float);s=Image.open(D0/f'f{f}.png').convert('RGB');d0=draw(body,c,passes=('clay',))['clay'];r=Image.fromarray(d0.astype('uint8')).convert('RGB')
 # Source and native overlay on same camera, choose crop that contains actual source/native tip and curve.
 actual=np.concatenate([x,c(rings[t>=.5].reshape(-1,3))[:,:2]],axis=0)
 xmin=max(0,int(actual[:,0].min())-18);xmax=min(s.width,int(actual[:,0].max())+18);ymin=max(0,int(actual[:,1].min())-25);ymax=min(s.height,int(actual[:,1].max())+20)
 p0=ImageDraw.Draw(s);p0.line([tuple(v)for v in x],fill='orange',width=3)
 p=ImageDraw.Draw(r);p.line([tuple(v)for v in x],fill='orange',width=2)
 for col,color in [(0,'magenta'),(2,'cyan'),(4,'green')]:
  v=c(curve(col)[t>=.5])[:,:2];p.line([tuple(a)for a in v],fill=color,width=2)
  for a in v:p.ellipse((a[0]-2,a[1]-2,a[0]+2,a[1]+2),fill=color)
 p.ellipse(tuple(np.r_[c(center[-1:])[0,:2]-3,c(center[-1:])[0,:2]+3]),fill='yellow')
 xy=(j%4*390,65+j//4*300);d.text((xy[0]+7,xy[1]+2),f'f{f} ({c.yaw:.1f}°): '+('held' if f in ct['held_tip_curve_and_mark_frames']else'fit'),font=fnt(14),fill='#203648')
 for i,im in enumerate([s,r]):
  crop=im.crop((xmin,ymin,xmax,ymax));crop.thumbnail((380,132),Image.Resampling.LANCZOS)
  board.paste(crop,(xy[0]+(390-crop.width)//2,xy[1]+23+i*136))
board.save(D/'tip/native-source-trace-board.jpg',quality=94,subsampling=0)
out={'source_control_sha256':hashlib.sha256(C.read_bytes()).hexdigest(),'native_candidate_sha256':hashlib.sha256(A.read_bytes()).hexdigest(),'native_tip_world':center[-1].tolist(),'native_eye':eye,'frontOnlyActualSurfaceTraceCandidates':candidates,'frontOnlySelection':candidates[0],'scope':'Source visible ink not necessarily physical existing crease; native actual triangulated UV-chart edge/front ridge candidates fixed front training camera only, matching curve shape without same-t guarantee. No model geometry changes.'}
(D/'tip/native-observation.json').write_text(json.dumps(out,indent=2))
