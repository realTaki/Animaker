"""Fit one neutral shape *relative to observed render residuals*. The frozen
registration is held constant; absolute skinned author coordinates, silhouette
hull widths and camera translation cannot leak into optimized parameters.
Only named TRAIN frames are decoded here. Holdout is scored by an independent
render run after the candidate has been chosen. No target or render is warped.
"""
from pathlib import Path
import sys,argparse,json,math
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.head_cage import section,fit_cage
from reference.pilot.calibration.rest_binding import load_head,LIFT
from base.fit.dense_turn import balance_observations
from tools.turnaround.cranial_receipt import rendered

def profile_at(mask,y):
 a=int(np.floor(y));t=y-a
 if a<0 or a+1>=len(mask):return None
 x1=np.flatnonzero(mask[a]);x2=np.flatnonzero(mask[a+1])
 if min(len(x1),len(x2))<3:return None
 return np.array([x1[0],x1[-1]])*(1-t)+np.array([x2[0],x2[-1]])*t
def fit(mesh,frames,images,samples,registration,cage,out):
 cfg=json.loads(cage.read_text());q=json.loads(registration.read_text())['joint_registration']
 # Private normalized poses artifact, from frozen selection. Do not score,
 # inspect or even open any holdout images inside the fitter.
 poses=[r for r in json.loads(samples.read_text())['poses'] if r['split']=='fit']
 if len(poses)<16:raise ValueError('Insufficient independent training directions')
 orig=load_head(mesh);lo,hi=cfg['restY'];mm=1000*(hi-lo);fractions=np.round(np.arange(.055,.965,.02),3)
 sec={h:section(orig,hi+LIFT-h*(hi-lo)) for h in fractions}
 obs=[];stats={};angles=set()
 for r in poses:
  f=r['frame'];az=r['yaw'];rad=np.radians(az);ca,si=np.cos(rad),np.sin(rad);src=Image.open(frames/f'{f:03d}.png').convert('RGB')
  H=505.*src.width/720.;V=369.;baseline=178/720*src.width
  n=images/f'{az:.2f}.png';n=n if n.exists() else images/f'{az}.png'
  if not n.exists() and abs(az)<1e-6:n=next(z for z in images.glob('*.png') if abs(float(z.stem))<1e-6)
  im=Image.open(n).convert('RGB');m1,m2=rendered(src),rendered(im)
  dx=q['coefficients'][0]+q['coefficients'][1]*ca+q['coefficients'][2]*si;dy=q['y_model_to_source_in_head_heights']
  for h in fractions:
   y=baseline+h*H;ys=centered=(y-src.height/2)/H
   ref=profile_at(m1,y);mod=profile_at(m2,im.height/2+(ys-dy)*V)
   if ref is None or mod is None:continue
   ref=(ref-src.width/2)/H;mod=(mod-im.width/2)/V+dx
   for j,side in enumerate(['L','R']):
    aa=abs(az);anterior=(j==0)==(az>0)
    if h<.48: region='vault'
    elif .49<h<.965 and 42<aa<104 and anterior and not .555<h<.70:region='cheek-jaw'
    else:continue
    X=1000*(sec[h][:,0]*ca-sec[h][:,2]*si);bare=np.min(X) if j==0 else np.max(X);du=mm*(ref[j]-mod[j])
    obs.append(dict(split='fit',yaw=az,h=h,side=side,frame=f,weight=1.,confidence=r['confidence'],uMm=bare+du,residualMm=du,region=region))
 obs=balance_observations(obs);delta,res=fit_cage(orig,cfg,obs,lift=LIFT,bound=1.65,locked_origin=True)
 # Trust region in local coarse parameters; do not move poles/neck or free
 # the camera to chase an acquisition artefact in a held frame.
 out.mkdir(parents=True,exist_ok=True);new={**cfg,'radialMm':(np.array(cfg['radialMm'])+delta).round(3).tolist()}
 (out/'candidate-cage.json').write_text(json.dumps(new,indent=2)+'\n')
 (out/'render-training.json').write_text(json.dumps({'origin':res['globalOriginMm'],'samples':obs,'newControls':delta.round(4).tolist(),'linearisedMAE':[res['baselineMm'][0],res['fitMm'][0]],'trainingFrames':[r['frame'] for r in poses]},separators=(',',':')))
 print('used',len(poses),'actual cameras,',len(obs),'real observations. Locked origin:',res['globalOriginMm'],'mm. Linearised',res['baselineMm'][0],'->',res['fitMm'][0],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('mesh','frames','rendered','splits','registration','cage','out')];a=p.parse_args();fit(a.mesh,a.frames,a.rendered,a.splits,a.registration,a.cage,a.out)
