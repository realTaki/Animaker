"""Actual observed source RGB/owner/depth and known shared native UV→P. No source bitmap/held."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
import native as n
repo,wd=map(Path,sys.argv[1:]);n.setup(repo)
cfg=json.load(open(wd/'config.json'));sel=json.load(open(wd/'selected.json'));ext=json.load(open(wd/'held-extension.json'))
T=time.monotonic();assert not (wd/'estimates-private.npz').exists()and not (wd/'A-actual.glb').exists()
for l in (wd/'fit-prereg.sha256').read_text().splitlines():
 h,p=l.split('  ',1);assert n.sha(wd/p)==h,p
assert n.sha(wd/'sample-private.npz')==sel['sampleSHA']
for s in sel['trainingInputs']:assert n.sha(wd/f"train-{s['view']}.npz")==s['sha']
z=np.load(wd/'sample-private.npz');P,N,chart,xy=z['P'],z['N'],z['chart'],z['xy'];valid=z['normalOK'];L=len(P)
S=cfg['atlasSize'];H,W=cfg['size'];data=[];edge=[]
for v,(yaw,pitch)in enumerate(cfg['train']):
 t=np.load(wd/f'train-{v}.npz');im=t['rgb'];own=t['owner'];depth=t['near']
 cam=n.camera(cfg,yaw,pitch);pr=cam(P);score=N@cam.axes[2]
 if bool(z['hairDouble']):score=np.abs(score)
 ij=np.floor(pr[:,:2]).astype(int);x,y=ij.T
 inside=(x>=0)&(x<W)&(y>=0)&(y<H)
 ix=np.clip(x,0,W-1);iy=np.clip(y,0,H-1)
 actual=own[iy,ix];obsz=depth[iy,ix]
 # only want true valid visible hair foreground
 base=inside&valid&(score>=cfg['minFaceDot'])&(actual>=0)
 matching=actual==chart
 # erosion tests same chart in cross-neighbor support, not whole hair mask
 cross=matching&((x>0)&(x<W-1)&(y>0)&(y<H-1))
 for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
  cross&=own[np.clip(iy+dy,0,H-1),np.clip(ix+dx,0,W-1)]==chart
 dz=np.abs(obsz-pr[:,2]);depthOK=dz<=cfg['maxDepthMismatchM']
 guard=base&cross&depthOK
 data.append({'color':im[iy,ix],'base':base,'guard':guard,'score':score,'matching':matching,'cross':cross,'depthOK':depthOK,'deltaDepth':dz})
 # Native train albedo color edges: actual owner and geometry depth separate.
 lum=im.astype(float)@np.array([.2126,.7152,.0722]);picked=np.isin(own,sel['selected']);stats={}
 for ax in (0,1):
  a,b=(np.s_[:-1,:],np.s_[1:,:])if ax==0 else (np.s_[:,:-1],np.s_[:,1:])
  avail=(picked[a]|picked[b])&(own[a]>=0)&(own[b]>=0)
  diff=abs(lum[a]-lum[b]);same=own[a]==own[b];dz=abs(np.where(np.isfinite(depth[a]),depth[a],0)-np.where(np.isfinite(depth[b]),depth[b],0))
  contrast=avail&(diff>=12)
  stats[str(ax)]={'allActualNeighborHairPairsTouchingSelected':int(avail.sum()),'trueRGBContrastGe12':int(contrast.sum()),'contrastSameChartNearWithin0p5mm':int((contrast&same&(dz<.0005)).sum()),'contrastDifferentChartWithDepthJumpGt2mm':int((contrast&~same&(dz>.002)).sum()),'allDifferentChartDepthJumpGt2mm':int((avail&~same&(dz>.002)).sum())}
 edge.append({'view':v,'axisCounts':stats})
def solve(arm):
 ids=[0]if arm=='A'else list(range(len(data)))
 goodkey='base'if arm=='B'else 'guard'
 scores=np.stack([np.where(data[i][goodkey],data[i]['score'],-np.inf)for i in ids])
 which=scores.argmax(0);best=scores[which,np.arange(L)]
 ch=np.array(ids)[which];direct=np.isfinite(best);ch=np.where(direct,ch,-1)
 color=np.zeros((L,3),np.uint8);match=np.zeros(L,bool);dept=np.zeros(L,bool);eroded=np.zeros(L,bool)
 for i in ids:
  m=ch==i;color[m]=data[i]['color'][m];match[m]=data[i]['matching'][m];dept[m]=data[i]['depthOK'][m];eroded[m]=data[i]['cross'][m]
 rows=[]
 for c in sel['charts']:
  k=c['chart'];x0,y0,x1,y1=c['rect'];m=chart==k
  ix=xy[m,0]-x0;iy=xy[m,1]-y0
  full=np.zeros((y1-y0,x1-x0),bool);full[iy,ix]=True;assert full.all()
  dr=np.zeros(full.shape,bool);dr[iy,ix]=direct[m]
  if not dr.any():raise ValueError(f'All direct observations missing {arm} chart {k}')
  field=np.zeros(full.shape+(3,),np.uint8);field[iy,ix]=color[m]
  # identical chart-local nearest fill, no other source/texture access
  idx=distance_transform_edt(~dr,return_distances=False,return_indices=True)
  field[~dr]=field[idx[0][~dr],idx[1][~dr]]
  color[m]=field[iy,ix]
  q=m&direct
  rows.append({'chart':k,'texels':int(m.sum()),'direct':int(q.sum()),'directFraction':float(q.sum()/m.sum()),'filled':int((m&~direct).sum()),
    'wrongOwnerChosen':int((q&~match).sum()),'depthMismatchChosen':int((q&~dept).sum()),
    'wrongOwnerOrDepthChosen':int((q&(~match|~dept)).sum()),'sameOwnerDepthButNoErodedSupport':int((q&match&dept&~eroded).sum()),
    'selectedViewCounts':[int((q&(ch==i)).sum())for i in range(len(data))]})
 return color,direct,ch,{'direct':int(direct.sum()),'directFraction':float(direct.mean()),'wrongOwnerChosen':int((direct&~match).sum()),'depthMismatchChosen':int((direct&~dept).sum()),'wrongOwnerOrDepthChosen':int((direct&(~match|~dept)).sum()),'sameOwnerDepthButNoErodedSupport':int((direct&match&dept&~eroded).sum()),'charts':rows}
report={};payload={}
for arm in 'ABC':
 color,direct,ch,m=solve(arm);payload[arm]=color;payload[arm+'_direct']=direct;payload[arm+'_view']=ch;report[arm]=m
assert report['A']['wrongOwnerOrDepthChosen']==report['C']['wrongOwnerOrDepthChosen']==0
assert report['A']['sameOwnerDepthButNoErodedSupport']==report['C']['sameOwnerDepthButNoErodedSupport']==0
np.savez_compressed(wd/'estimates-private.npz',**payload)
s={'scope':'Exact actual observed training native source RGB in fixed calibrated camera. Source bitmap/held images not accessed by fit. A front-only same-owner depth guard; B/C same six source image views, C extra actual owner+depth. Nearest-fill within true same native chart, explicit measured-vs-filled coverage. Known-source oracle only.','selectedSHA':n.sha(wd/'selected.json'),'sampleSHA':sel['sampleSHA'],'heldExtensionSHA':n.sha(wd/'held-extension.json'),'result':report,'trainPigmentVsOverlapDiagnostic':edge,'estimateSHA':n.sha(wd/'estimates-private.npz'),'elapsedSeconds':time.monotonic()-T}
(wd/'fit-result.json').write_text(json.dumps(s,indent=2,sort_keys=True,allow_nan=False)+'\n')
for k,v in report.items():print(k,v,flush=True)
