"""Scout actual source-neutral near-eye ordinary RGB support and isolated forward cue.
Only known-source prior source label truth used for qualification, no target images/fit.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
from base.qa.render_views import raster
D=Path(__file__).resolve().parent;m=Model()
def cue(rgb):
    q=rgb.astype(int);yy=np.arange(len(rgb))[:,None]
    return (q[:,:,0]>=150)&(q[:,:,0]-q[:,:,1]>=70)&(q[:,:,0]-q[:,:,2]>=90)&(yy>=197)&(yy<265)
def iso(p,y,side):
    ids=[13,17]if side==1 else[14,18];sel=np.isin(m.owner,ids);F=m.F[sel];u0=m.uv[sel]
    c=m.camera(y);h,b,d=raster(c(p),F,c.size,one_sided=False);ok=h>=0
    u=np.einsum('ij,ijk->ik',b[ok],u0[h[ok]]);x=np.clip(np.floor(u[:,0]*m.tex.shape[1]).astype(int),0,m.tex.shape[1]-1);z=np.clip(np.floor((1-u[:,1])*m.tex.shape[0]).astype(int),0,m.tex.shape[0]-1)
    rgb=np.full((*ok.shape,3),240,np.uint8);rgb[ok]=m.tex[z,x,:3];return rgb
def stat(q):
    y,x=np.nonzero(q);return {'pixels':len(y),'centroidXY':[float(x.mean()),float(y.mean())]if len(y)else None}
rows=[]
for y in [-75,-58,-35,35,58,75]:
    f=m.render(m.P,y,True);s=1 if y>0 else -1
    a=iso(m.P,y,s);b=iso(m.P,y,-s);st=stat(cue(a));ot=stat(cue(b));mid=(st['centroidXY'][0]+ot['centroidXY'][0])/2
    xx=np.arange(m.size[1])[None,:];roi=(xx>=mid)if st['centroidXY'][0]>mid else(xx<mid)
    aa=cue(a)&roi;bb=cue(f['rgb'])&roi
    true=np.isin(f['owner'],[13,17]if s==1 else[14,18]);nearPrecision=float((bb&true).sum()/bb.sum())
    i,j=stat(aa),stat(bb)
    z={'yaw':y,'nearSourceOpticalSide':s,'sourceNeutralProjectedMidX':mid,'fixedRoiPositiveX':bool(st['centroidXY'][0]>mid),'sourceNeutralIsolatedROI':i,'sourceNeutralActualVisibleROI':j,'sourceOnlyNearEyeLabelPrecision':nearPrecision,'actualVisibleIsolatedRatio':j['pixels']/i['pixels'],'neutralActualNearCentroidBiasPx':float(np.linalg.norm(np.array(i['centroidXY'])-j['centroidXY']))}
    rows.append(z);print(y,s,round(mid,1),i['pixels'],j['pixels'],nearPrecision,round(z['neutralActualNearCentroidBiasPx'],3))
out={'sourceFBXSHA':m.rawSHA,'originalAtlasSHA':m.textureSHA,'actualSourceNeutralNearRoi':rows,'scope':'Actual neutral source only. Near eye ROI from known neutral projected centers, actual neutral source labels used solely to qualify RGB cue purity. No target acquisition or fitting. Source geometry not seen as target truth.'}
(D/'neutral-near-eye-roi-qualification.json').write_text(json.dumps(out,indent=2))
