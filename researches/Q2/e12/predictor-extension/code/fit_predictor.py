"""Frozen extension, train-time oracle masks only. Original E12 candidates retained exactly."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--original',required=True,type=Path);ap.add_argument('--e9',required=True,type=Path);ap.add_argument('--inference',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
 a=ap.parse_args();orig=a.original;out=a.output;out.mkdir(exist_ok=False)
 f=orig/'candidate/freeze.json'; assert sha(f)==P['parent_freeze'];F=json.loads(f.read_text())
 assert sha(orig/'fit_depth.py')==P['parent_fit_source']
 assert sha(a.e9/'fit.py')==P['e9_fit_source']
 sys.path[:0]=[str(orig),str(a.e9)];import fit_depth as old;import fit as e9
 o=orig/'observations';r=o/'receipt.json';assert sha(r)==F['sourceObservationSHA256'];r=json.loads(r.read_text())
 obs=[];norm=[]
 for row in r['train']:
  p=o/row['name'];assert sha(p)==row['sha256'];x=np.load(p);assert set(x.files)=={'mask','labels'};obs.append((row['camera'],dict(x)))
 for row in r['normal']:
  p=o/row['path'];assert sha(p)==row['sha256'];x=np.load(p);assert set(x.files)=={'normal','valid','mask'};norm.append(dict(x))
 ir=a.inference/'receipt.json';R=json.loads(ir.read_text());assert R['protocol_sha256']==sha(ROOT/'protocol.json') and R['infer_source_sha256']==sha(ROOT/'infer_predictor.py')
 assert R['model_sha256']==P['model']['export_sha256'] and [v['input_sha256'] for v in R['rows']]==P['source_rgb_sha']
 assert F['eligible'];rows=[];files={}
 for k,row in enumerate(F['rows']):
  t=time.perf_counter();cam,v=obs[k];m=v['mask'];N=norm[k]['normal'];nvalid=norm[k]['valid']
  Y0,X0,lo0,hi0,_=e9.intervals(obs,k)
  pr=orig/'candidate'/f'registered-depth-{k:02d}.npz';assert sha(pr)==F['files'][f'candidate/{pr.name}'];reg=np.load(pr)
  use=reg['valid'][Y0,X0]&nvalid[Y0,X0];Y,X,lo,hi=[v[use] for v in (Y0,X0,lo0,hi0)];valid=np.zeros(m.shape,bool);valid[Y,X]=True
  assert len(Y)==row['commonPixels'];A=orig/'candidate'/row['arms']['A0-hull-front']['file'];assert sha(A)==row['arms']['A0-hull-front']['sha256'];assert np.array_equal(valid,np.load(A)['valid'])
  p=a.inference/R['rows'][k]['path'];assert sha(p)==R['rows'][k]['sha256'];d=np.load(p)['depth'];assert d.shape==m.shape and np.isfinite(d).all()
  yy,xx=np.where(m);width=int(xx.max()-xx.min()+1);z,gauge=old.gauge(d[Y,X],lo,hi,width)
  assert gauge['sign']==1
  J,jdiag=old.joint(N,v['labels'],Y,X,z,m.shape);res={}
  for arm,zz in [('P-predictor-depth',z),('J-predictor-normal',J)]:
   dm=np.full(m.shape,np.nan,np.float32);dm[Y,X]=zz/cam['scale'];f=out/f'{arm}-{k:02d}.npz';np.savez_compressed(f,depth_m=dm,valid=valid)
   vi=np.maximum(lo-zz,0)+np.maximum(zz-hi,0);res[arm]=dict(file=f.name,sha256=sha(f),intervalViolationRate=float((vi>1e-6).mean()),intervalViolationMeanMm=float(vi.mean()/cam['scale']*1000));files[f.name]=sha(f)
  rows.append(dict(camera=cam,commonPixels=len(Y),sourcePixels=int(m.sum()),gauge=gauge,jointDiagnostics=jdiag,arms=res,wallSeconds=time.perf_counter()-t))
  print('fit',k,'support',len(Y),'gauge',gauge['scalePxPerP10P90'],gauge['offsetPx'],'time',rows[-1]['wallSeconds'],flush=True)
 fr=dict(scope='Original E12 fit controls and additional two DAV2 CPU arms, no truth, exact same support',protocol_sha256=sha(ROOT/'protocol.json'),fit_source_sha256=sha(Path(__file__)),parent_freeze_sha256=P['parent_freeze'],inference_sha256=sha(ir),source_observations_sha256=F['sourceObservationSHA256'],rows=rows,files=files)
 (out/'freeze.json').write_text(json.dumps(fr,indent=2,allow_nan=False)+'\n');print('FREEZE',sha(out/'freeze.json'),flush=True)
if __name__=='__main__':main()
