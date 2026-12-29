"""Evaluator source setup: exact two native section planes; only declared cuffs+rig+train RGB/mask exported."""
import sys,json,hashlib,ctypes as C,subprocess
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O))
from reduce import repair
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
S=512;span=.19;center=np.array([.003,0.,0.]);train=[0,45,90,135];held=[[25,0],[70,0],[115,0],[160,0],[45,22]];cuts=[-.075,.082]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)
def project(P,theta,tilt=0):
 a=np.deg2rad(theta);b=np.deg2rad(tilt);near=np.array([np.sin(b),np.cos(a)*np.cos(b),np.sin(a)*np.cos(b)]);right=unit(np.array([1.,0,0])-near*near[0]);up=np.cross(near,right);B=np.stack([right,up,near],axis=1);x=(P-center)@B;x[:,:2]*=S/span;x[:,1]*=-1;x[:,:2]+=S/2;return np.ascontiguousarray(x),B
def ptr(x):return C.c_void_p(x.ctypes.data)
def lib():
 p=D/'raster.so'
 if not p.exists():subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(D/'raster.cpp'),'-o',str(p)],check=True)
 x=C.CDLL(str(p));x.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)];return x
def render(P,F,theta,tilt=0):
 X,B=project(P,theta,tilt);F=np.ascontiguousarray(F,'i4');cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n=np.zeros_like(P)
 for j in range(3):np.add.at(n,F[:,j],cross)
 n=np.ascontiguousarray(unit(n)@B);fn=np.ascontiguousarray(unit(cross)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();owner=np.zeros(len(F),'i4');im=[np.full((S,S),245,'u1')for _ in range(3)];lib().raster(S,ptr(X),ptr(n),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(x)for x in im])
 return ids>=0,im[0],im[2]
def clip(a):
 W,rep=repair(a);names=a['joints'].tolist();origin=a['bind'][names.index('LowerArm_L'),:3,3];P=a['P']-origin;F=a['F'];pts=[];ws=[];new={};fl=[];source=[]
 def add(f,b):
  support=np.where(b>1e-10)[0];orig=f[support];x=b@P[f];w=b@W[f];idx=np.where(np.abs(x[0]-np.array(cuts))<1e-10)[0]
  if len(support)==1:key=('old',int(orig[0]))
  else:
   assert len(support)==2 and len(idx)==1,(support,idx,x);key=('cut',int(idx[0]),*sorted(map(int,orig)));x[0]=cuts[idx[0]]
  if key not in new:new[key]=len(pts);pts.append(x);ws.append(w)
  else:assert np.max(np.abs(pts[new[key]]-x))<1e-10
  return new[key]
 for i,f in enumerate(F):
  # source x slice disjoint from other body surfaces by actual connected support;
  # select L arm weighted family to prevent unrelated geometry, not a builder source input.
  arm=[names.index(q)for q in ('UpperArm_L','LowerArm_L','UpperArm_Twist_L','LowerArm_Twist_L','Hand_L','Shoulder_L')]
  if W[f][:,arm].sum(1).max()<.5 or P[f,0].max()<cuts[0]or P[f,0].min()>cuts[1]:continue
  poly=list(np.eye(3))
  for cut,s in [(cuts[0],1),(cuts[1],-1)]:
   out=[]
   for b,c in zip(poly,poly[1:]+poly[:1]):
    u=(b@P[f])[0];v=(c@P[f])[0];x=s*(u-cut)>=0;y=s*(v-cut)>=0
    if x:out.append(b)
    if x!=y:out.append(b+(c-b)*((cut-u)/(v-u)))
   poly=out
   if not poly:break
  if len(poly)<3:continue
  ix=[add(f,b)for b in poly]
  for j in range(1,len(ix)-1):fl.append([ix[0],ix[j],ix[j+1]]);source.append(i)
 P=np.asarray(pts);F=np.asarray(fl,int);W=np.asarray(ws)
 E=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);U,ii,ct=np.unique(np.sort(E,axis=1),axis=0,return_index=True,return_counts=True);assert ct.max()<=2;bd=E[ii[ct==1]];loops=[]
 for cut in cuts:
  z=bd[np.max(np.abs(P[bd,0]-cut),axis=1)<1e-9];d={a:b for a,b in z};i=min(d);rr=[i]
  while d[rr[-1]]!=i:rr.append(d[rr[-1]]);assert len(rr)<=len(z)
  assert len(rr)==len(z);loops.append(np.array(rr))
 assert len(bd)==sum(map(len,loops)),(len(bd),list(map(len,loops)));assert (W>1e-10).sum(1).max()<=4
 return P,F,W,loops,origin,rep,np.array(source)
def main():
 a=np.load(O/'PC-source-private.npz');P,F,W,cuffs,origin,rep,faceids=clip(a);obs=D/'observation';truth=D/'eval-private';obs.mkdir();truth.mkdir()
 np.savez_compressed(truth/'source.npz',P=P,F=F,W=W,cuff0=cuffs[0],cuff1=cuffs[1],original_face_ids=faceids,origin=origin)
 np.savez_compressed(obs/'rig-only.npz',bind=a['bind'],parent=a['parent'],joints=a['joints'],origin=origin)
 packet={'camera':{'resolution':S,'span':span,'center':center.tolist(),'train_theta_deg':train,'held':held},'cuts':cuts,'cuff_P':[P[r].tolist()for r in cuffs],'cuff_W':[W[r].tolist()for r in cuffs],'source_native_rig_sha':sha(obs/'rig-only.npz'),'captures':{}}
 for i,x in enumerate(train):
  mask,cl,wi=render(P,F,x);assert mask.any();Image.fromarray(mask.astype('u1')*255).save(obs/f'train-{i}-mask.png');Image.fromarray(cl).save(obs/f'train-{i}-rgb.png');packet['captures'][str(i)]={'theta':x,'mask_sha':sha(obs/f'train-{i}-mask.png'),'rgb_sha':sha(obs/f'train-{i}-rgb.png'),'pixels':int(mask.sum())}
 save(obs/'packet.json',packet)
 r={'source_sha':sha(O/'PC-source-private.npz'),'actual_source_T':len(F),'actual_source_V':len(P),'actual_cuff_counts':list(map(len,cuffs)),'actual_cuff_max_influences':[int((W[r]>1e-10).sum(1).max())for r in cuffs],'source_private_sha':sha(truth/'source.npz'),'observation_packet_sha':sha(obs/'packet.json'),'actual_source_weight_repair':rep}
 save(D/'prepare-receipt.json',r);print(r,flush=True)
if __name__=='__main__':main()
