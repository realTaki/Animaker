"""Measure the real standard-loader ID masks recorded by captureRegistered.
Exact source/candidate cameras and raw GLB/PNG digests must agree; source
eye and jaw annotations are manually observed, not inferred 3D cameras.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image
if len(sys.argv)!=7:raise SystemExit('usage: measure-calm-views.py OLD.glb NEW.glb old-camera-receipt.json new-camera-receipt.json source-profile.json out.json')
old,new,oldmeta,newmeta,profile,out=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
A,B=json.loads(oldmeta.read_text()),json.loads(newmeta.read_text());assert A['assetSHA']==sha(old)and B['assetSHA']==sha(new)
def one(receipt,path,time,w,field):
 rows=[r for r in receipt['records']if r['mode']=='id' and r['time']==time and r[field]==w];assert len(rows)==1,(time,w,field,rows)
 r=rows[0];f=Path(r['file']);assert f.name==str(f);p=path.parent/f;assert sha(p)==r['sha256'];return r,p
def metric(obs,r,p):
 box=r['crop'];x0,y0,x1,y1=box;assert x1-x0==y1-y0
 s=(x1-x0)/900;im=np.asarray(Image.open(p).convert('RGB'));assert im.shape==(900,900,3);eyes=[];curvature=[]
 for rgb in [[204,85,119],[85,204,119]]:
  hit=(im==rgb).all(2);Y,X=np.where(hit);assert len(X)>0
  eyes.append([float(x0+X.min()*s),float(y0+Y.min()*s),float(x0+X.max()*s),float(y0+Y.max()*s)])
  xx=np.linspace(X.min()+.2*(X.max()-X.min()),X.max()-.2*(X.max()-X.min()),25).astype(int);yy=np.array([np.where(hit[:,x])[0].min()for x in xx]);curve=np.polyval(np.polyfit(xx,yy,1),xx);curvature.append(float(np.sqrt(np.mean((yy-curve)**2))*s))
 jaw=[];skin=(im==[64,35,30]).all(2)
 for y,l,right in obs['jawTrace']:
  X=np.where(skin[int(round((y-y0)/s))])[0];assert len(X)
  jaw.append([y,float(x0+X.min()*s),float(x0+X.max()*s)])
 wh=lambda b:np.array([[v[2]-v[0],v[3]-v[1]]for v in b])
 return {'visibleEyeWidthHeight':wh(eyes).tolist(),'eyeWidthHeightMAE':float(np.abs(wh(eyes)-wh(obs['eyeVisibleFill'])).mean()),'upperFillEdgeAffineRMS':curvature,'heldOutJawEdgeMAE':float(np.abs(np.asarray(jaw)[:,1:]-np.asarray(obs['jawTrace'])[:,1:]).mean())if jaw else None,'imageSHA':r['sha256']}
report=[]
for obs in json.loads(profile.read_text())['observations']:
 t=obs['time'];ro,po=one(A,oldmeta,t,0,'blink');rp,pp=one(A,oldmeta,t,obs['partialBlinkWeight'],'blink');rn,pn=one(B,newmeta,t,obs['calmWeight'],'calm')
 assert ro['camera']==rp['camera']==rn['camera']and ro['crop']==rp['crop']==rn['crop']==obs['crop'],t
 assert ro['closedSmile']==rp['closedSmile']==rn['closedSmile']==obs['closedSmileWeight'],t
 row={'time':t,'camera':rn['camera'],'priorOpen':metric(obs,ro,po),'priorPartial':metric(obs,rp,pp),'newCalm':metric(obs,rn,pn)}
 report.append(row)
 print(t,row['priorPartial']['eyeWidthHeightMAE'],'->',row['newCalm']['eyeWidthHeightMAE'])
out.write_text(json.dumps({'oldSHA':A['assetSHA'],'newSHA':B['assetSHA'],'scope':'Manual approximate visible fill boxes and held-out jaw rows; fixed actual camera per observation, no true camera or image likeness assertion.','observations':report},indent=2)+'\n')
