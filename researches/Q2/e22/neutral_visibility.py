"""Source-only actual iris visibility geometry qualification, no target acquire/fit."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.render_views import raster
D=Path(__file__).resolve().parent;m=Model();sel=np.isin(m.owner,[13,14,17,18]);F=m.F[sel];uv=m.uv[sel]
def color(a):
    q=a.astype(int);yy=np.arange(len(a))[:,None]
    return (q[:,:,0]>=150)&(q[:,:,0]-q[:,:,1]>=70)&(q[:,:,0]-q[:,:,2]>=90)&(yy>=197)&(yy<265)
def isolated(p,y):
    c=m.camera(y);h,b,d=raster(c(p),F,c.size,one_sided=False);ok=h>=0
    u=np.einsum('ij,ijk->ik',b[ok],uv[h[ok]]);x=np.clip(np.floor(u[:,0]*m.tex.shape[1]).astype(int),0,m.tex.shape[1]-1);z=np.clip(np.floor((1-u[:,1])*m.tex.shape[0]).astype(int),0,m.tex.shape[0]-1)
    rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=m.tex[z,x,:3];return rgb
def stats(a):
    y,x=np.nonzero(color(a));return {'pixels':len(x),'centroidXY':[float(x.mean()),float(y.mean())]if len(x)else None}
rows=[];board=Image.new('RGB',(7*210,462),(240,244,248));d=ImageDraw.Draw(board);font=ImageFont.load_default(size=16)
d.text((8,5),'Actual source neutral: full visible red cue versus isolated physical optical projection; not target data',font=font,fill=(25,35,50))
for i,y in enumerate([-75,-58,-35,0,35,58,75]):
    f=m.render(m.P,y)['rgb'];a=isolated(m.P,y);x=stats(f);z=stats(a)
    rows.append({'yaw':y,'wholeActualVisibleRGB':x,'isolatedSourceOpticalRGB':z,'visibleToIsolatedPixelRatio':x['pixels']/z['pixels'],'centroidMismatchPx':float(np.linalg.norm(np.array(x['centroidXY'])-z['centroidXY']))})
    d.text((i*210+6,28),f'{y:+d}°',font=font,fill=(20,30,45))
    for j,r in enumerate([f,a]):
        rr=r.copy();rr[color(rr)]=[26,155,255];b=Image.fromarray(rr).resize((204,204));board.paste(b,(i*210+3,50+j*205))
board.save(D/'neutral-visibility-board.jpg',quality=90)
out={'sourceFBXSHA':m.rawSHA,'originalAtlasSHA':m.textureSHA,'selectedActualOpticalTriangles':int(sel.sum()),'actualNeutralObservations':rows,'scope':'Original actual neutral gaze only. Source prior isolated optical projection vs visible full source head RGB; ordinary RGB cue thresholds selected on source-neutral known geometry, not target part masks.'}
(D/'neutral-observation-visibility.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
