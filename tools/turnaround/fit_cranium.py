"""Regenerate one physical cage. Expects calibrated outer edges, not pixels
from unregistered artwork. The source content and private videos stay local.
Crown-height fractions and edge limits are explicit in the per-character notes.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.head_cage import fit_cage
from reference.pilot.calibration.rest_binding import load_head,LIFT
def prepare(raw,cfg,poses):
 H=(cfg['restY'][1]-cfg['restY'][0])*1000;out=[];cam=poses['registration'];roll=np.radians(cam['sharedRollDeg']);c,s=np.cos(roll),np.sin(roll)
 for key,v in raw['views'].items():
  if key not in poses['views']:continue
  q=poses['views'][key];yaw=q['yaw'];a=abs(yaw)
  for h,left,right in v['source_curve']:
   for idx,(side,edge) in enumerate([('L',left),('R',right)]):
    # Auto contours in the pinna band often trace an ear rather than skull.
    # In a profile only the anterior silhouette below the vault is accepted;
    # posterior neck/collar and partly occluded cheeks are not a skull target.
    anterior=(side=='L')==(yaw>0)
    if h<.055 or h>.965:continue
    if .48<h<.8 and (a<39 or a>155 or not anterior):continue
    if h>=.8 and ((a>105) or (a>30 and not anterior)):continue
    if h>.91 and a<30:continue
    refX=(v['source_vault_center_x']-cam['axisX'])/cam['frontalHeadHeightPx']+edge
    refY=(v['source_crown_y']-cam['crownY'])/cam['frontalHeadHeightPx']+h
    u= c*refX+s*(refY-.50); hh=-s*refX+c*(refY-.50)+.50
    forw=(a<105 and anterior and h>.79)
    out.append(dict(frame=v['frame'],yaw=yaw,h=round(hh,4),side=side,uMm=u*H,
      weight=(.65 if a>=103 else 1.)*(.70 if .48<h<.81 else 1.)*(1.16 if forw else 1.),split=q['split']))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mesh',type=Path);p.add_argument('curves',type=Path);p.add_argument('cage',type=Path);p.add_argument('poses',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 cfg=json.loads(a.cage.read_text());obs=prepare(json.loads(a.curves.read_text()),cfg,json.loads(a.poses.read_text()));tri=load_head(a.mesh)
 c,res=fit_cage(tri,cfg,obs,lift=LIFT,bound=5.5);a.out.mkdir(parents=True,exist_ok=True);(a.out/'cage.json').write_text(json.dumps({**cfg,'radialMm':c.round(3).tolist()},indent=2)+'\n')
 (a.out/'residuals.json').write_text(json.dumps({'fit':res,'samples':obs},separators=(',',':')));print({k:v for k,v in res.items() if k not in ('predictedMm','beforeMm','iterations')})
 for v in sorted(set(o['yaw'] for o in obs)):
  ids=np.array([o['yaw']==v for o in obs]);before,after=[np.array(res[k])[ids] for k in ['beforeMm','predictedMm']];target=np.array([o['uMm'] for o in obs])[ids]
  print(v,'MAE(mm)',round(np.abs(before-target).mean(),3),'->',round(np.abs(after-target).mean(),3))
 print(c.round(2))
