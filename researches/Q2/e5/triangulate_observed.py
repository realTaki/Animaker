"""Q2/e5: triangulate independent RGB-reader observations, never source geometry."""
import json, argparse, hashlib, itertools
from pathlib import Path
import numpy as np

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frames(p):
 d=json.loads(Path(p).read_text())
 if isinstance(d,dict):
  d=d.get('frames',d.get('annotations',d))
  if isinstance(d,dict):d=[{'frame':k,'marks':v} for k,v in d.items()]
 out={}
 for a in d:
  id=a['frame'];assert id not in out
  out[id]=a['marks']
 return out

def solve(obs):
 A=np.concatenate([a['A'] for a in obs],axis=0);b=np.concatenate([a['xy']-a['off'] for a in obs])
 sigma=np.array([a['sigma'] for a in obs])
 base=1/sigma**2
 weights=base.copy()
 J=A*np.repeat(np.sqrt(base),2)[:,None]
 sv=np.linalg.svd(J,compute_uv=False);rank=int(np.linalg.matrix_rank(J))
 cond=float(sv[0]/sv[-1]) if rank==3 else float('inf')
 for k in range(4): # initial WLS then three fixed robust updates
  j=A*np.repeat(np.sqrt(weights),2)[:,None];y=b*np.repeat(np.sqrt(weights),2)
  x=np.linalg.lstsq(j,y,rcond=None)[0]
  err=np.linalg.norm((A@x-b).reshape(-1,2),axis=1)
  if k<3:weights=base*np.minimum(1,2*sigma/np.maximum(err,1e-12))
 rms=float(np.sqrt(np.sum(base*err**2)/base.sum()))
 return dict(x=x,rank=rank,cond=cond,err=err,rms=rms,info=j.T@j)

def main(template,roster,reader1,reader2,outdir):
 D=Path(outdir);assert not D.exists();D.mkdir()
 templatePath=template
 template=json.loads(Path(template).read_text());ident=[s['id'] for s in template['semantic_slots']]
 cam={v['frame']:v['camera'] for v in json.loads(Path(roster).read_text())}
 r1,r2=frames(reader1),frames(reader2);assert set(r1)==set(r2)==set(cam)
 tracks={i:[] for i in ident};reject=[]
 for f,c in cam.items():
  for i in ident:
   a=r1[f].get(i);b=r2[f].get(i)
   if not a or not b:reject.append([f,i,'missing_annotation']);continue
   def usable(x):return x.get('visibility')=='visible' and x.get('confidence') in ('medium','high') and all(isinstance(x.get(k),(int,float)) and np.isfinite(x[k]) and 0<=x[k]<720 for k in ('x','y'))
   if not usable(a) or not usable(b):reject.append([f,i,'not_both_visible_medium_or_high']);continue
   aa=np.array([a['x'],a['y']]);bb=np.array([b['x'],b['y']]);dist=float(np.linalg.norm(aa-bb))
   if dist>4:reject.append([f,i,'reader_disagreement',dist]);continue
   sig=max(1.5 if a['confidence']==b['confidence']=='high' else 2.5,.5*dist)
   tracks[i].append(dict(frame=f,xy=(aa+bb)/2,sigma=sig,A=np.asarray(c['A']),off=np.asarray(c['off']),near=np.asarray(c['R'])[2],disagreement=dist))
 rows={};accepted={}
 for i,obs in tracks.items():
  row=dict(n=len(obs),frames=[o['frame'] for o in obs],readerDisagreementsPx=[o['disagreement'] for o in obs])
  rows[i]=row
  if len(obs)<3:row.update(status='reject',reason='fewer_than_3_views');continue
  sep=max(float(np.rad2deg(np.arccos(np.clip(a['near']@b['near'],-1,1)))) for a,b in itertools.combinations(obs,2))
  row['maxSeparationDeg']=sep
  if sep<25:row.update(status='reject',reason='angular_separation');continue
  fit=solve(obs)
  row.update(rank=fit['rank'],condition=fit['cond'] if np.isfinite(fit['cond']) else None,reprojectionRMSpixels=fit['rms'],perViewErrorPx=fit['err'].tolist())
  if fit['rank']!=3 or fit['cond']>10 or fit['rms']>3:row.update(status='reject',reason='triangulation_rank_condition_or_residual');continue
  loo=[];lc=[];bad=False
  for j,o in enumerate(obs):
   l=solve(obs[:j]+obs[j+1:]);lc.append(l['cond'] if np.isfinite(l['cond']) else None)
   if l['rank']!=3 or l['cond']>20:bad=True
   loo.append(float(np.linalg.norm(o['A']@l['x']+o['off']-o['xy'])))
  row.update(leaveOneOutPx=loo,leaveOneOutCondition=lc)
  if bad or max(loo)>6:row.update(status='reject',reason='leave_one_out');continue
  # Lower bound from actual pixel-resolution metre prior, residual variance from LOO.
  sig=np.array([o['sigma'] for o in obs]);inflation=max(1.,float(np.mean((np.array(loo)/sig)**2)/2))
  cov=np.linalg.inv(fit['info'])*inflation
  ev,U=np.linalg.eigh(cov);ev=np.maximum(ev,(1/1350)**2);cov=(U*ev)@U.T
  row.update(status='accepted',covarianceInflation=inflation,sigmaMm=(np.sqrt(ev)*1000).tolist())
  accepted[i]={'target':fit['x'].tolist(),'covariance':cov.tolist()}
 def family(i):return 'eyes' if i.startswith('canthus') else 'ears' if i.startswith('tragus') else 'mouth' if i.startswith('mouth') else 'nose' if i=='nose_tip' else 'chin'
 fam=sorted(set(family(i)for i in accepted))
 eligible=bool(len(accepted)>=6 and len(fam)>=3 and any(i.startswith('canthus_negative') for i in accepted) and any(i.startswith('canthus_positive') for i in accepted) and any(family(i) in ('nose','mouth')for i in accepted))
 summary=dict(eligible=eligible,acceptedCount=len(accepted),families=fam,identities=rows,rejectedObservationRows=reject,inputSHA256={str(Path(p).name):sha(p)for p in (reader1,reader2,templatePath,roster)},rawObservationCount=2*len(cam)*len(ident),note='RGB-only reader disagreement, triangulation and leave-one-out training observations only; no true xyz input.')
 (D/'triangulation-aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
 (D/'accepted-tracks-private.json').write_text(json.dumps(dict(eligible=eligible,targets=accepted),indent=2,allow_nan=False))
 print(json.dumps(dict(eligible=eligible,accepted=list(accepted),families=fam),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('template');p.add_argument('roster');p.add_argument('reader1');p.add_argument('reader2');p.add_argument('out');a=p.parse_args();main(a.template,a.roster,a.reader1,a.reader2,a.out)
