"""Fit ONE residual cage to a frozen GLB and audited poses from a turntable.
Input JSON: registration (original pixel dimensions, crown/axis and one scale),
frames [{frame,yaw,confidence,usable?}], holdout [{centre,halfWidth}]. Uses
true triangle silhouettes rather than an ellipsoid or neural image warp.
Outputs one candidate, not a promoted style; sign-off still requires renders.
"""
import sys,json,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.dense_turn import select_views,balance_observations,summary
from base.fit.head_cage import fit_cage
from reference.pilot.calibration.rest_binding import load_head,LIFT
from tools.turnaround.cranial_source import curve
from tools.turnaround.fit_cranium import prepare

def run(mesh,frames,poses,cage,out,step,bound):
 cfg=json.loads(cage.read_text());j=json.loads(poses.read_text());reg=j['registration']
 views,coverage=select_views(j['frames'],[(v['centre'],v['halfWidth']) for v in j['holdout']],step,j.get('guardDegrees',3),j.get('minConfidence',.5))
 if len(views)<16 or coverage['maxGapDeg']>42:raise ValueError('Insufficient full-turn coverage for a dense fit: '+str(coverage))
 obs=[];raw={'views':{}};vp={};ims={};rowmask={}
 for v in views:
  f=v['frame'];p=frames/f'{f:03d}.png';im=Image.open(p).convert('RGB');scale=im.width/float(reg.get('sourceWidth',720));H=reg['frontalHeadHeightPx']*scale
  top,cx,edge,m=curve(im,H);key=str(f)
  # Only actual foreground rows, not points on the neck/collar or occluding ears.
  raw['views'][key]=dict(frame=f,source_crown_y=top/scale,source_vault_center_x=cx/scale,source_curve=edge[::3])
  vp[key]=v;ims[f]=im;rowmask[f]=m
 obs=prepare(raw,cfg,dict(registration=reg,views=vp));conf={v['frame']:v['confidence'] for v in views}
 for o in obs:o['confidence']=conf[o['frame']]
 obs=balance_observations(obs)
 tri=load_head(mesh);delta,res=fit_cage(tri,cfg,obs,lift=LIFT,bound=bound)
 # cage_rows shares y and its stationary azimuth profile; only a small
 # update about the already manufactured head is allowed. Test exact final
 # renders separately to catch residual composition/triangle error.
 out.mkdir(parents=True,exist_ok=True);new={**cfg,'radialMm':(np.array(cfg['radialMm'])+delta).round(3).tolist()}
 (out/'candidate-cage.json').write_text(json.dumps(new,indent=2)+'\n')
 target=np.array([o['uMm'] for o in obs]);before=np.array(res['beforeMm'])-target;after=np.array(res['predictedMm'])-target
 metrics={**coverage,'shapeUpdateMaxMm':float(abs(delta).max()),'before':summary(before,obs),'candidate':summary(after,obs),'originMm':res['globalOriginMm'],'type':'analytic triangles, physical bounds, static optics unchanged'}
 (out/'dense-metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
 (out/'constraints.json').write_text(json.dumps(dict(poses=views,samples=obs,before=res['beforeMm'],candidate=res['predictedMm']),separators=(',',':')))
 # Fixed crop/scale in source coordinates across the entire turn. Cyan is
 # source silhouette used, grey baseline triangles, red candidate triangles.
 # Show sparse trusted bands separately; never connect an occluded gap.
 hh=(cfg['restY'][1]-cfg['restY'][0])*1000;cams=sorted(views,key=lambda v:v['yaw']);tw,th=128,153;hhpx=119.
 roles=(('fit','#314151'),('holdout','#ab4028'))
 for role,col in roles:
  sel=[v for v in cams if v['split']==role];cols=min(8,len(sel));sh=Image.new('RGB',(cols*tw,((len(sel)+cols-1)//cols)*th+24),'#f5f6f7');d=ImageDraw.Draw(sh);d.text((5,3),'Source + actual triangle silhouettes / '+role,fill=col)
  for ii,v in enumerate(sel):
   f=v['frame'];im=ims[f];fac=im.width/reg.get('sourceWidth',720);H=reg['frontalHeadHeightPx']*fac;xf=reg['axisX']*fac;yf=reg['crownY']*fac
   tile=im.transform((tw,th-17),Image.Transform.AFFINE,(H/hhpx,0,xf-(tw/2)*H/hhpx,0,H/hhpx,yf-5*H/hhpx),Image.Resampling.BICUBIC);dt=ImageDraw.Draw(tile)
   # Calibration transforms apply only once; inverse shared roll for drawing
   rr=np.deg2rad(reg['sharedRollDeg']);cr,sr=np.cos(rr),np.sin(rr)
   ids=[i for i,o in enumerate(obs) if o['frame']==f]
   for idx,color in [(res['beforeMm'],'#888d93'),(res['predictedMm'],'#f02f52'),(target,'#00ad9c')]:
    for side in ['L','R']:
     prev=None
     for n in [i for i in ids if obs[i]['side']==side]:
      h=obs[n]['h'];u=idx[n]/hh;y=h-.5;p=(tw/2+hhpx*(cr*u-sr*y),5+hhpx*(sr*u+cr*y+.5))
      if prev is not None and h-prev[0]<.041:dt.line([prev[1],p],fill=color,width=1)
      prev=(h,p)
   x=(ii%cols)*tw;y=(ii//cols)*th+23;sh.paste(tile,(x,y));d.text((x+2,y+th-16),f"f{f} / {v['yaw']:+.1f} deg",fill=col)
  sh.save(out/f'analytic-{role}.jpg',quality=92)
 print(json.dumps({k:v for k,v in metrics.items() if k!='excludedFrames'},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['mesh','frames','poses','cage','out']];p.add_argument('--step',type=float,default=7.5);p.add_argument('--bound',type=float,default=2.0);a=p.parse_args();run(a.mesh,a.frames,a.poses,a.cage,a.out,a.step,a.bound)
