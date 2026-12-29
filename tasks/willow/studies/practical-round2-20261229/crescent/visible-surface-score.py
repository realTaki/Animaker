from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
p=argparse.ArgumentParser();p.add_argument('--native',default='outer-order/willow-v8.glb');p.add_argument('--output',default='crescent/v8-training-mask.json');p.add_argument('--held',action='store_true');arg=p.parse_args()
A=D/arg.native;model=PosedGLB(A);parts=list(model.parts());P,F,owner=join(parts);names=[p.name for p in parts];name='Willow hair v2 | Cheek curl | viewer-right flared hook/0';oid=names.index(name);H=parts[oid].points
# V8 exact previous guide fixes ROI in all candidates; never condition on new silhouette.
old=PosedGLB(D/'outer-order/willow-v8.glb');V=next(p.points for p in old.parts()if p.name==name)
m=next(q for q in json.load(open(D/'run/new-hair-meshes-v5b.json'))if q['name']=='Cheek curl | viewer-right flared hook');t=np.array(m['railStations'])
def guide(X):
 p=X[:len(t)*8].reshape(-1,8,3);q=p[:,2].copy();q[-1]=(p[-1,0]+p[-1,4])/2;return q
q0=guide(V);q=guide(H);assert np.array_equal(q0,q),'source guide changes unexpectedly'
t0=.69;tt=np.linspace(t0,1,81)
G=np.stack([np.interp(tt,t,q0[:,i])for i in range(3)],axis=-1)
ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));obs=json.load(open(D/'crescent/source-boundaries.json'))
frames=obs['training']+(obs['held']if arg.held else[]);res=[]
for f in frames:
 info=ct['cameras'][str(f)];c=Camera(info['target_m'],info['picture_height_m'],info['yaw_deg'],info['pitch_deg'],size=(info['pixels'][1],info['pixels'][0]))
 A0=ct['local_terminal_guide']['observed_polyline_by_frame'][str(f)];r=obs['boundaries'][str(f)];up=np.asarray(r['upper']);lo=np.asarray(r['lower'])
 mask=Image.new('1',(c.size[1],c.size[0]));d=ImageDraw.Draw(mask);d.polygon([tuple(x)for x in np.concatenate([up,lo[::-1]])],fill=1);src=np.array(mask,dtype=bool)
 q=c(G)[:,:2];start=q[0];v=(q[4]-q[0]);v/=np.linalg.norm(v)
 yy,xx=np.mgrid[:c.size[0],:c.size[1]];roi=((xx+.5-start[0])*v[0]+(yy+.5-start[1])*v[1]>=0)
 pol=np.concatenate([up,lo]);mn=pol.min(0)-8;mx=pol.max(0)+8;roi&=(xx+.5>=mn[0])&(xx+.5<=mx[0])&(yy+.5>=mn[1])&(yy+.5<=mx[1])
 # Actual physically visible hook native owner, all real opaque parts, exact source camera, no isolated shape substitutions.
 hit,_,_=raster(c(P),F,c.size,np.array([not a.two_sided for a in parts])[owner]);actual=(hit>=0)&(owner[np.maximum(hit,0)]==oid)
 a=src&roi;b=actual&roi
 e=a&~binary_erosion(a);h=b&~binary_erosion(b)
 res.append({'frame':f,'role':'held'if f in obs['held']else'fit','sourcePixels':int(a.sum()),'nativeVisibleHookPixels':int(b.sum()),'overlap':int((a&b).sum()),'IoU':float((a&b).sum()/max((a|b).sum(),1)),'truthCoverage':float((a&b).sum()/max(a.sum(),1)),'nativePrecision':float((a&b).sum()/max(b.sum(),1)),'edgeMeanPx':float((distance_transform_edt(~e)[h].mean()+distance_transform_edt(~h)[e].mean())/2) if h.any()else None})
 print(f,res[-1])
out={'native_sha256':hashlib.sha256(A.read_bytes()).hexdigest(),'scope':'Approximate manual source visible terminal polygon between upper/lower strokes, distal>=fixed V8 guide start cross-section plane in same exact cameras. Native actual visible hook owner pixels, not isolated mask. Source art not native truth. This is nominal source silhouette diagnostic, no inferring hidden back or clipping to new candidate.', 'views':res}
(D/arg.output).write_text(json.dumps(out,indent=2))
