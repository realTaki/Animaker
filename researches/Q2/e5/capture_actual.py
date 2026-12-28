"""Q2/e5 authorized private Barbara acquisition; source geometry is not a fitter input."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.ndimage import label,binary_fill_holes
from PIL import Image
from raster_common import camera,raster
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def world(a):return np.asarray(a,float)[...,[0,2,1]]*[1,1,-1]
def load_source(source,cfg):
 s=Path(source)
 for k,h in cfg['source_sha256'].items():assert sha(s/k)==h,k
 d={o['name']:o for o in json.loads((s/'private-geometry-arrays.json').read_text())}
 rc=json.loads((s/'private-component-receipt.json').read_text())
 body=next(o for o in rc['objects'] if o['name']=='Body')
 part=next(g for g in body['groups'] if g['slot']==0)['components']
 P=[];F=[];N=[];C=[];name=[];offset=0
 for o,ids,color,kind in [
 ('Face',None,cfg['colors']['skin'],'carrier'),('Face_Eye',None,cfg['colors']['skin'],'carrier'),
 ('Brow',None,cfg['colors']['brow'],'optical'),('EyeStar',None,cfg['colors']['glint'],'optical'),
 ('Body',sum([part[i]['triangle_indices']for i in (11,12)],[]),cfg['colors']['iris'],'optical'),
 ('Body',sum([part[i]['triangle_indices']for i in (13,14,15,16)],[]),cfg['colors']['glint'],'optical')]:
  a=d[o];ii=np.asarray(a['I'],int)
  if ids is None:ids=np.arange(len(ii))
  assert len(set(ids))==len(ids)
  u,iv=np.unique(ii[ids],return_inverse=True)
  p=world(np.asarray(a['P'],float)[u]);f=iv.reshape(-1,3)
  n=world(np.asarray(a['N'],float)[ids])
  P.append(p);F.append(f+offset);N.append(n);C.append(np.tile(color,(len(f),1)));name.extend([kind]*len(f));offset+=len(p)
 return np.concatenate(P),np.concatenate(F),np.concatenate(N),np.concatenate(C),np.array(name)
def jsoncam(c):return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()}
def check_front(m):
 labs,n=label(m,np.ones((3,3),int));sizes=np.bincount(labs.ravel());sizes[0]=0
 main=binary_fill_holes(labs==np.argmax(sizes))
 y,x=np.where(main);x0,x1=x.min(),x.max()+1;y0,y1=y.min(),y.max()+1;H=y1-y0
 rows=[];ok=True
 for v in np.linspace(0,1,13):
  yy=y0+(.015+.97*v)*H;iy=int(np.floor(yy));part=main[max(0,iy-1):iy+2]
  spans=[]
  fills=[]
  for row in part:
   k=np.flatnonzero(row)
   if len(k):spans.append((int(k[0]),int(k[-1])+1))
  if not spans:rows.append(dict(y=float(yy),ok=False));ok=False;continue
  l,r=np.median(spans,axis=0);width=r-l
  denom=max(1,(int(np.ceil(r))-int(np.floor(l)))*len(part))
  fill=float(part[:,int(np.floor(l)):int(np.ceil(r))].sum()/denom)
  q=bool(width>=8 and fill>=.85)
  rows.append(dict(y=float(yy),span=[float(l),float(r)],fill=fill,ok=q));ok &=q
 return dict(front_main_pixels=int(main.sum()),front_pixels=int(m.sum()),bbox=[int(x0),int(y0),int(x1),int(y1)],connected_main=bool(label(main,np.ones((3,3),int))[1]==1),rows=rows,ok=bool(ok and x1-x0>=100 and y1-y0>=100 and m.sum()>=10000))
def capture_train(src,cfgpath,out):
 cfg=json.loads(Path(cfgpath).read_text());D=Path(out);D.mkdir();A=D/'annotation-only';A.mkdir();M=D/'mask-only';M.mkdir()
 P,F,N,C,kind=load_source(src,cfg)
 print('Actual selected vertices/triangles and carrier tris:',len(P),len(F),sum(kind=='carrier'),flush=True)
 receipt=[];fit=[];eligible=True
 for i,(yaw,elev) in enumerate(cfg['train']):
  name=f'v{i:02d}';c=camera(yaw,elev)
  a=raster(P,F,c,N,C)
  assert a['mask'].any()
  yy,xx=np.where(a['mask']);framed=bool(min(xx.min(),yy.min(),c['W']-1-xx.max(),c['W']-1-yy.max())>=5)
  eligible &=framed
  Image.fromarray(a['rgb']).save(A/(name+'.png'))
  Image.fromarray(np.uint8(a['mask'])*255).save(M/(name+'.png'))
  receipt.append(dict(frame=name,yaw=yaw,elevation=elev,sha256=sha(A/(name+'.png'))))
  fit.append(dict(frame=name,camera=jsoncam(c),maskSHA=sha(M/(name+'.png')),pixels=int(a['mask'].sum()),framed=framed))
  if i==0:front=check_front(a['mask'])
  print(name,yaw,elev, int(a['mask'].sum()),'framed',framed,flush=True)
 eligible &=front['ok'] and front['connected_main']
 (A/'roster.json').write_text(json.dumps(receipt,indent=2))
 (M/'roster.json').write_text(json.dumps(fit,indent=2))
 (D/'train-eligibility.json').write_text(json.dumps(dict(eligible=bool(eligible),source_vertices=len(P),source_triangles=len(F),carrier_triangles=int(sum(kind=='carrier')),front=front,views=fit),indent=2))
 print('TRAIN ELIGIBLE:',bool(eligible),'FRONT',front['bbox'],front['front_pixels'],'row min fill',min(q.get('fill',0) for q in front['rows']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('config');p.add_argument('out');a=p.parse_args();capture_train(a.source,a.config,a.out)
