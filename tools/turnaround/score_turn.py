"""Image-domain verification in a single frozen coordinate system. Contains
no shape-fitting code. Scores all named cameras in exactly one requested split.
Non-skull bands are reported separately; camera and source evidence never
become gameplay assets. Phase-aligned render poses must be supplied on disk.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.turnaround.cranial_receipt import rendered
from tools.turnaround.rendered_cranium import profile_at

def frame(root,q):
 return next(f for f in root.glob('*.png') if abs(float(f.stem)-q)<.006)
def score(spec,regfile,source,before,after,split,out):
 rows=[q for q in json.loads(spec.read_text())['poses'] if q['split']==split]
 reg=json.loads(regfile.read_text())['joint_registration'];out.mkdir(parents=True,exist_ok=True);tot={}
 for v in rows:
  try:A=frame(before,v['yaw']);B=frame(after,v['yaw'])
  except StopIteration:continue
  a=np.deg2rad(v['yaw']);c=reg['coefficients'];dx=c[0]+c[1]*np.cos(a)+c[2]*np.sin(a);dy=reg['y_model_to_source_in_head_heights']
  src=Image.open(source/(str(v['frame']).zfill(3)+'.png')).convert('RGB');S=505.*src.width/720.;src0=178*src.width/720.;M=369
  masks=[rendered(s) for s in (src,Image.open(A),Image.open(B))];errs={}
  for h in np.arange(.055,.979,.01):
   ys=src0+h*S;ym=masks[1].shape[0]/2+((ys-src.height/2)/S-dy)*M
   spans=[profile_at(m,y) for m,y in zip(masks,[ys,ym,ym])]
   if any(p is None for p in spans):continue
   s=(spans[0]-src.width/2)/S;z=[(p-(masks[k+1].shape[1]/2))/M+dx for k,p in enumerate(spans[1:])]
   for k in range(2):
    aa=abs(v['yaw']);anterior=(k==0)==(v['yaw']>0)
    region='vault' if h<.48 else 'cheekAndJaw' if .49<h<.965 and 42<aa<104 and anterior and not .555<h<.70 else 'baseOfNeck' if h>.80 and aa>109 else None
    if region:errs.setdefault(region,[]).append([200*abs(t[k]-s[k]) for t in z])
  tot[v['frame']]=dict(yaw=v['yaw'],**{k:np.mean(vv,axis=0).round(3).tolist() for k,vv in errs.items()})
 res={k:np.mean([v[k] for v in tot.values() if k in v],axis=0).round(3).tolist() for k in ('vault','cheekAndJaw','baseOfNeck') if any(k in v for v in tot.values())}
 print(split,len(tot),'/',len(rows),res,flush=True);(out/f'{split}.json').write_text(json.dumps({'ready':len(tot)==len(rows),'counts':[len(tot),len(rows)],'meanByAngleInPixelsAt200':res,'observations':tot},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ('poses','registration','source','before','after')];p.add_argument('split',choices=['fit','holdout']);p.add_argument('out',type=Path);a=p.parse_args();score(a.poses,a.registration,a.source,a.before,a.after,a.split,a.out)
