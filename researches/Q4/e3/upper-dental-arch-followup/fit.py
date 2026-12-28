"""Fit independent arch using training masks and optionally geometric normals only."""
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from common import C,sha,dump,Raster,make,write_glb,read_glb
cross=np.array([[0,1,0],[1,1,1],[0,1,0]],bool)
def border(m):return m&~binary_erosion(m,structure=cross,border_value=0)
def fit_one(arm,train,raster,out):
 receipt=json.loads((train/'observations.json').read_text());assert receipt['view_angles']==C['train_views'] and receipt['size']==C['fit_resolution']
 rows=[]
 for k,v in enumerate(C['train_views']):
  mask=train/f'mask{k}.npy';assert sha(mask)==receipt['files'][mask.name];m=np.load(mask,allow_pickle=False);assert m.dtype==bool and m.shape==(C['fit_resolution'],)*2 and m.any()
  b=border(m);row={'view':v,'mask':m,'border':b,'distance':distance_transform_edt(~b)}
  if arm=='B':
   nn=train/f'normal{k}.npy';assert sha(nn)==receipt['files'][nn.name];n=np.load(nn,allow_pickle=False);q=binary_erosion(m,structure=cross);w=n[q,2]**2;assert w.sum()>0
   row.update(n=n[q],q=q,w=w)
  rows.append(row)
 lo=np.array(C['lower']);hi=np.array(C['upper']);x=(np.array(C['initial'])-lo)/(hi-lo);S=C['fit_resolution'];r=Raster(raster);nc=0;trace=[];clock=time.monotonic()
 def objective(x):
  nonlocal nc
  nc+=1;P,F=make(lo+x*(hi-lo));cm=[];nm=[]
  for row in rows:
   m,d,n,i=r(P,F,row['view'],S);s=row['mask']
   if not m.any():
    contour=1+np.sqrt(2);nn=1.
   else:
    b=border(m);dt=distance_transform_edt(~b);contour=1-float((m&s).sum())/(m|s).sum()+.5*(float(row['distance'][b].mean())+float(dt[row['border']].mean()))/S
    if arm=='B':
     dot=np.clip(np.sum(n[row['q']]*row['n'],axis=1),-1.,1.)
     cost=np.where(m[row['q']],(1-dot)/2,1.);nn=float(np.dot(cost,row['w'])/row['w'].sum())
   cm.append(contour)
   if arm=='B':nm.append(nn)
  return float(np.mean(cm)+(C['normals_weight']*np.mean(nm) if arm=='B' else 0.)),float(np.mean(cm)),float(np.mean(nm)) if arm=='B' else None
 cur=objective(x);trace.append({'round':0,'loss':cur,'parameters':(lo+x*(hi-lo)).tolist()})
 for i,step in enumerate(C['normalized_steps']):
  for j in range(len(x)):
   # Each coordinate tests both directions from the same current point, no hidden evaluation.
   xx=x.copy();xx[j]=np.clip(xx[j]+step,0,1);p=objective(xx)
   xy=x.copy();xy[j]=np.clip(xy[j]-step,0,1);q=objective(xy)
   if p[0]<cur[0] and p[0]<=q[0]:x,cur=xx,p
   elif q[0]<cur[0]:x,cur=xy,q
  trace.append({'round':i+1,'loss':cur,'parameters':(lo+x*(hi-lo)).tolist()})
 assert nc==577
 P,F=make(lo+x*(hi-lo));path=out/f'{arm}.glb';write_glb(path,P,F);p2,f2,n2=read_glb(path)
 assert np.array_equal(F,f2) and np.max(np.abs(P-p2))<1e-4 and np.allclose(np.linalg.norm(n2,axis=1),1,atol=1e-6)
 f=out/f'{arm}-controls.json';dump(f,{'arm':arm,'readObservationFiles':[f'mask{i}.npy' for i in range(3)]+([f'normal{i}.npy' for i in range(3)] if arm=='B' else []),'calls':nc,'elapsedSeconds':time.monotonic()-clock,'initialAndRoundTrace':trace,'candidate_sha256':sha(path),'maxExportQuantizationMm':float(np.max(np.abs(P-p2))),'boundHits':int(np.sum((x<1e-12)|(x>1-1e-12)))})
 print(arm,cur,'calls',nc,'sec',time.monotonic()-clock,'sha',sha(path),flush=True)
 return {p.name:sha(p) for p in [f,path]}
def main():
 a=argparse.ArgumentParser();a.add_argument('--train',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--raster',type=Path,required=True);a=a.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
 # Separate completed A before B, no warm start, same exact inputs and fixed calls.
 r=fit_one('A',a.train,a.raster,a.out);dump(a.out/'A-before-B.json',r)
 r.update(fit_one('B',a.train,a.raster,a.out));r['A-before-B.json']=sha(a.out/'A-before-B.json')
 dump(a.out/'freeze.json',{'candidateFiles':r,'preregSha256':sha(Path(__file__).parent/'code.sha256'),'observationManifestSha256':sha(a.train/'observations.json'),'rasterBinarySha256':sha(a.raster)})
 print('frozen',sha(a.out/'freeze.json'),flush=True)
if __name__=='__main__':main()
