"""Actual native Akane neutral camera-only observability qualification; no target shape or fit."""
from pathlib import Path
import sys,hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
sys.path.insert(0,str(Path(os.environ['ANIMAKE_Q1E8_DEPS'])))
from model import Model
from base.qa.render_views import Camera,raster
ROOT=Path(__file__).resolve().parent;m=Model();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert m.rawSHA=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926';keys=('EYE_UP','EYE_DOWN','EYE_BIG');assert all(k in m.G['shapes']for k in keys);source_controls={k:{'actualSourceNativeActiveV':int(np.sum(np.linalg.norm(m.G['shapes'][k],axis=1)>1e-7)),'actualSourceNativeMaxMM':float(np.linalg.norm(m.G['shapes'][k],axis=1).max()*1000)}for k in keys}

def render(P,yaw,distance,span=None):
    c=Camera(m.target,m.span if span is None else span,yaw,0,m.size,distance=distance);xy=c(P);hit,bc,dep=raster(xy,m.F,c.size,one_sided=False);ok=hit>=0;bb=bc[ok];
    if distance is not None:
        inv=xy[m.F[hit[ok]],2];bb=bb*inv;bb=bb/bb.sum(1)[:,None]
    uv=np.einsum('ni,nij->nj',bb,m.uv[hit[ok]]);x=np.clip(np.floor(uv[:,0]*m.tex.shape[1]).astype(int),0,m.tex.shape[1]-1);y=np.clip(np.floor((1-uv[:,1])*m.tex.shape[0]).astype(int),0,m.tex.shape[0]-1);rgb=np.full(ok.shape+(3,),240,np.uint8);rgb[ok]=m.tex[y,x,:3];return rgb,ok,c

def feature(rgb,mask):
    c=rgb.astype(np.int16);rr=(c[:,:,0]>=150)&(c[:,:,0]-c[:,:,1]>=70)&(c[:,:,0]-c[:,:,2]>=90)&mask;yy,xx=np.nonzero(mask);xmed=192;ys,xs=np.nonzero(rr);rb=[]
    for sel in (xs<xmed,xs>=xmed):
        u,v=xs[sel],ys[sel];rb.append({'pixels':len(u),'centroidXY':[float(u.mean()),float(v.mean())]if len(u)else None,'bboxXYXY':[int(u.min()),int(v.min()),int(u.max()),int(v.max())]if len(u)else None})
    return {'sourceMaskBBoxXYXY':[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],'sourceVisibleCuePixels':len(xs),'sourceRedCuePerScreenHalf':rb,'actualReadObservabilityNoPartMask':True}
rows=[];board=Image.new('RGB',(3*300+50,660),'#e8edf0');d=ImageDraw.Draw(board);f=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',19);sf=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15);d.text((10,8),'Actual original Akane: neutral camera projection changes apparent shape',font=f,fill='#25384c')
for i,y in enumerate((0,55)):
 for j,dist in enumerate((None,.38,.78)):
    rgb,mask,c=render(m.P,y,dist);r=feature(rgb,mask);r['actualCamera']=c.describe();rows.append(r);d.text((12+j*315,42+i*306),str(y)+'° / '+('orthographic'if dist is None else f'perspective {dist:.2f} m'),font=sf,fill='#25384c');im=Image.fromarray(rgb);im.thumbnail((290,275));board.paste(im,(12+j*315,68+i*306))
board.save(ROOT/'actual-native-neutral-camera-qualification.jpg',quality=92);rec={'sourceOriginalFBXSHA':m.rawSHA,'sourceOriginalTextureSHA':m.textureSHA,'sourceNativeHeadModelMetadata':'actual source Akane PC original source head+optics selected source native components; source true ordinary atlas lookup, perspective-correct interpolation 1/z weighting, no material engine parity','sourceKnownOriginalHeadNeutralSpanM':float(m.span),'prospectiveNativeActualIdentityControls':source_controls,'actualNeutralViews':rows,'targetShapeFitRun':False};(ROOT/'neutral-perspective-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(sha(ROOT/'neutral-perspective-qualification.json'),sha(ROOT/'actual-native-neutral-camera-qualification.jpg'));print(json.dumps([{'yaw':x['actualCamera']['yaw_deg'],'d':x['actualCamera']['distance_m'],'bbox':x['sourceMaskBBoxXYXY'],'red':x['sourceRedCuePerScreenHalf']}for x in rows],indent=2))
