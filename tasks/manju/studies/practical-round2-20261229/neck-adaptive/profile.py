"""Exact long-arm native Hermite radial shape; read-only profile sampling analysis."""
from pathlib import Path
import sys,numpy as np,json,hashlib
D=Path(__file__).parent;L=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_LONG_WORK}'));R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();SRC=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));M=PosedGLB(SRC);assert sha(SRC)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476';assert sha(L/'candidate-neck-bridge.glb')=='e258b5075ad97f94f1d46e4c92e7bae7eba3af4826309b5a5df5e456ab2a88bd';pf=json.loads((L/'topology-preflight.json').read_text());z=np.load(L/'topology-preflight-private.npz');assert sha(L/'topology-preflight-private.npz')==pf['privateSHA256'];roster={n:(a,j,p)for a,j,n,p in M.surfaces()};H=roster['head/0'][2];B=roster['skin.shared-body-field/0'][2];ha={k:M.array(v)for k,v in H['attributes'].items()};ba={k:M.array(v)for k,v in B['attributes'].items()};hp=ha['POSITION'];bp=ba['POSITION'];hf=M.array(H['indices']).reshape(-1,3);bf=M.array(B['indices']).reshape(-1,3);hkeep=z['keep'];bc=z['bodyCap'];Hf=hf[hkeep];Bf=np.delete(bf,bc,axis=0);O=z['polarOriginXZ']
def phase(P,ids):
 ids=np.array(ids,int);q=P[ids][:,[0,2]]-O;s=np.mod(np.arctan2(q[:,0],q[:,1])+np.pi,2*np.pi)/(2*np.pi);k=np.argmin(s);ids=np.roll(ids,-k);s=np.roll(s,-k);assert np.all(np.diff(s)>0);return ids,s
bi,bu=phase(bp,z['bodyRing'][::-1]);hi,hu=phase(hp,z['headRawRing']);low=bp[bi].copy();up=hp[hi].copy()
def geoNormals(P,F):
 q=P[F];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);out=np.zeros_like(P)
 for j in range(3):np.add.at(out,F[:,j],N)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-30)
physicalH=z['P'];physicalF=z['F'][hkeep];ii=z['ii'];hn=geoNormals(physicalH,physicalF)[ii[hi]];bn=geoNormals(bp,Bf)[bi]
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-30)
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def rays(P,u,s,V=None):
 ss=np.where(s<u[0],s+1,s);U=np.r_[u,u[0]+1];ind=np.searchsorted(U,ss,side='right')-1;ind=np.clip(ind,0,len(u)-1);k=(ind+1)%len(u);a=P[ind][:,[0,2]]-O;b=P[k][:,[0,2]]-O;theta=2*np.pi*s-np.pi;d=np.stack([np.sin(theta),np.cos(theta)],1);l=-cross2(a,d)/cross2(b-a,d);assert np.min(l)>-1e-8 and np.max(l)<1+1e-8
 Q=P[ind]+l[:,None]*(P[k]-P[ind]);radius=((Q[:,[0,2]]-O)*d).sum(1);assert radius.min()>.015 and np.max(abs(cross2(Q[:,[0,2]]-O,d)))<1e-8
 return Q,radius,d,None if V is None else V[ind]+l[:,None]*(V[k]-V[ind])
def params(s):
 L,r0,d,NL=rays(low,bu,s,bn);U,r1,du,NH=rays(up,hu,s,hn);NL=unit(NL);NH=unit(NH);den0=(NL[:,[0,2]]*d).sum(1);den1=(NH[:,[0,2]]*d).sum(1);assert min(den0.min(),den1.min())>.45
 dr0=-NL[:,1]/den0;dr1=-NH[:,1]/den1;assert max(abs(dr0).max(),abs(dr1).max())<.8
 dy=U[:,1]-L[:,1];return L,U,r0,r1,d,dy,dr0,dr1
def profile(s,t,deriv=False):
 L,U,r0,r1,d,dy,dr0,dr1=params(s)
 t=np.asarray(t,float).reshape(-1,1)
 r=(2*t**3-3*t**2+1)*r0+(t**3-2*t**2+t)*dy*dr0+(-2*t**3+3*t**2)*r1+(t**3-t**2)*dy*dr1
 p=np.empty((len(t),len(s),3));p[:,:,[0,2]]=O+r[:,:,None]*d;p[:,:,1]=L[:,1]+t*dy
 assert r.min()>.015
 if not deriv:return p
 dr=(6*t**2-6*t)*r0+(3*t**2-4*t+1)*dy*dr0+(-6*t**2+6*t)*r1+(3*t**2-2*t)*dy*dr1
 dp=np.empty_like(p);dp[:,:,[0,2]]=dr[:,:,None]*d;dp[:,:,1]=dy
 return p,dp
