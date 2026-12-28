"""Actual fixed source anatomical cameras, true indexed clay/wire/observable gap masks. Shared original CPU renderer."""
import ctypes,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;O=R/'evaluation';size=360
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(x):return x/max(np.linalg.norm(x),1e-20)
def ptr(x):return ctypes.c_void_p(x.ctypes.data)
def project(P,eye,center):
 right=unit(np.cross(np.cross(eye,[1,0,0]),eye));up=np.cross(eye,right);v=P-center
 return np.ascontiguousarray(np.c_[size*(.5+v@right/.24),size*(.5-v@up/.24),v@eye]),right,up
def normals(P,F):
 g=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for k in range(3):np.add.at(N,F[:,k],g)
 return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-20)
def draw(lib,P,F,eye,center,wire=False,quad=None):
 A,rt,up=project(P,eye,center);now=normals(P,F);N=np.ascontiguousarray(np.c_[now@rt,now@up,now@eye]);Cl=np.ones((len(P),3),np.float64);uv=np.zeros((len(P),2),np.float64);I=np.ascontiguousarray(F,np.int32);tex=np.zeros((1,1,3),np.uint8);fac=np.ones(3,np.float64);light=np.ascontiguousarray(unit(np.array([-.3,.65,.8])),np.float64);dep=np.full((size,size),-np.inf,np.float64);img=np.full((size,size,3),[29,35,45],np.uint8)
 lib.draw(size,size,ptr(A),ptr(N),ptr(Cl),ptr(uv),ptr(I),len(F),ptr(tex),0,0,10497,10497,ptr(fac),1,0,1,ptr(light),ptr(dep),ptr(img))
 if wire:
  q=F if quad is None else quad;E=np.unique(np.sort(np.concatenate([q[:,[k,(k+1)%q.shape[1]]] for k in range(q.shape[1])]),axis=1),axis=0)
  for i,j in E:
   v,w=A[i],A[j];ns=max(2,int(np.linalg.norm(v[:2]-w[:2])*2)+1);z=v+np.linspace(0,1,ns)[:,None]*(w-v);x=np.floor(z[:,0]).astype(int);y=np.floor(z[:,1]).astype(int);ok=(x>=0)&(x<size)&(y>=0)&(y<size);x,y,h=x[ok],y[ok],z[ok,2];ok=np.isfinite(dep[y,x])&(h>=dep[y,x]-.0008);img[y[ok],x[ok]]=[43,56,78]
 return Image.fromarray(img),np.isfinite(dep)
def main():
 libfile=Path(sys.argv[1]);assert sha(libfile)=='e3039274d65e49e8a9eb4384a0f8e147af8449670d698dec07fe1161878ba010';lib=ctypes.CDLL(str(libfile.resolve()));lib.draw.restype=None
 p=json.load(open(R/'prospective-plan.json'));D=np.load(O/'posed-private.npz');src=np.load(R/'source'/'hand-private.npz');center=np.array([.04,-.004,.006]);views={'dorsal':[0,1,0],'palm':[0,-1,0],'lateral':[0,0,1],'oblique+':[0,.75,.65],'oblique-':[0,.75,-.65]};out=O/'raster';out.mkdir(exist_ok=True);rows=[];maskmap={}
 for clip in ['bind']+[x['clip'] for x in p['actualHeldPoses']]:
  o=D[f'{clip}_origin'];M=D[f'{clip}_frame'];rr=views if clip=='bind' else {'dorsal':views['dorsal'],'oblique+':views['oblique+']}
  for name,v in rr.items():
   eye=unit(np.array(v,float));ms={}
   for arm in ('source','A','B'):
    P=(D[f'{arm}_{clip}_P']-o)@M;I=D[f'{arm}_I'];im,m=draw(lib,P,I,eye,center);im.save(out/f'{arm}-{clip}-{name}.png');ms[arm]=m
    if clip=='bind' and name in ('dorsal','oblique+'):
     w,_=draw(lib,P,I,eye,center,True);w.save(out/f'{arm}-{clip}-{name}-wire.png')
   rr0={a:dict(iou=float((ms['source']&v).sum()/(ms['source']|v).sum()),pixels=int(v.sum())) for a,v in ms.items() if a!='source'}
   rows.append(dict(clip=clip,view=name,arms=rr0))
   if clip=='bind' and name=='dorsal':maskmap=ms
 # True source foreground-free inter-digit gap within fixed observed root-tip polygons.
 rods=src['rods'];gaps=[]
 for l,r in ((0,1),(1,2),(2,3),(3,4)):
  Q=np.r_[rods[l],rods[r][::-1]];pr,_,_=project(Q,np.array([0,1.,0]),center);z=Image.new('L',(size,size));ImageDraw.Draw(z).polygon([tuple(q) for q in pr[:,:2]],fill=255);m=(np.asarray(z)>0)&~maskmap['source'];count=int(m.sum())
  gaps.append(dict(pair=[l+1,r+1],sourceObservedGapPixels=count,arms={a:dict(falseFill=int((m&maskmap[a]).sum()),fraction=float((m&maskmap[a]).sum()/count) if count else None)for a in 'AB'}))
 B=np.load(R/'candidate'/'B-physical-private.npz');P=B['lowP'];Q=B['lowF'];F=np.asarray([f for a,b,c,d in Q for f in ((a,b,c),(a,c,d))],int)
 for k in ('dorsal','oblique+','lateral'):
  im,_=draw(lib,P,F,unit(np.array(views[k],float)),center,True,Q);im.save(out/f'B-low-{k}.png')
 vals=[x['arms']['B']['iou'] for x in rows if x['clip']=='bind'];gate=bool(np.mean(vals)>=.9 and all(x['arms']['B']['fraction']<=.1 for x in gaps if x['sourceObservedGapPixels']>0))
 result=dict(scope='Actual indexed physical mesh geometric clay/visible wire and fixed calibrated source bind mask. Original peer illustration not reproduced.',rows=rows,observedGaps=gaps,meanBindIoUB=float(np.mean(vals)),silhouetteGapGate=gate,rasterBinarySHA256=sha(libfile))
 (O/'raster.json').write_text(json.dumps(result,indent=2));print('SILHOUETTE',result['meanBindIoUB'],gaps,'gate',gate,flush=True)
if __name__=='__main__':main()
