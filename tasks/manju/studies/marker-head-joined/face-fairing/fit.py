"""One frozen local fairing of actual Manju front surface; held images absent."""
import argparse,time,json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import null_space
from common import *
D=Path(__file__).resolve().parent
def step(u):
 t=np.clip(u,0,1);return t*t*t*(10+t*(-15+6*t))
def envelope(w):
 x=np.abs(w[:,0]);h=-w[:,1];z=w[:,2]
 return step((x-.015)/.06)*step((.35-x)/.08)*step((h-.48)/.08)*step((.94-h)/.06)*step((z-.12)/.10)
def knots(n):
 return np.r_[np.zeros(4),np.linspace(0,1,n-2)[1:-1],np.ones(4)]
def basis(w):
 # Original vertex coordinates only: symmetric depth-control chart.
 x=np.clip((np.abs(w[:,0])-.015)/(.35-.015),0,1);h=np.clip((-w[:,1]-.48)/(.94-.48),0,1)
 X=BSpline.design_matrix(x,knots(5),3).toarray();Y=BSpline.design_matrix(h,knots(6),3).toarray()
 return (X[:,:,None]*Y[:,None,:]).reshape(len(w),30)*envelope(w)[:,None]
def anchor_rows(notes,pre,w,f,norm):
 o=notes['front'];assert o['frame']==pre['frame_split']['train'][0]==0
 y=pre['global_alignment']['train_yaws'][0];xy,depth=project_raw(w,pre,y)
 view=np.array([np.sin(np.radians(y)),0,np.cos(np.radians(y))]);front=norm@view>0
 tri=xy[f];A=tri[:,1]-tri[:,0];B=tri[:,2]-tri[:,0];det=A[:,0]*B[:,1]-A[:,1]*B[:,0]
 items=[]
 for k in ('eye.R','eye.L'):
  p=np.asarray(o[k],float);ids=[np.argmin(p[:,0]),np.argmax(p[:,0]),np.argmin(p[:,1]),np.argmax(p[:,1])]
  for tag,i in zip(('leftmost','rightmost','uppermost','lowermost'),ids):items.append((k+'.'+tag,p[i]))
 for i,p in enumerate(o['mouth']):items.append((f'mouth.{i}',np.asarray(p,float)))
 rec=[]
 for name,p in items:
  q=p-np.array(pre['raw_crop_xyxy'][:2]);v=q[None,:]-tri[:,0]
  den=np.where(abs(det)>1e-10,det,1.)
  u=(v[:,0]*B[:,1]-v[:,1]*B[:,0])/den;t=(A[:,0]*v[:,1]-A[:,1]*v[:,0])/den
  weight=np.c_[1-u-t,u,t];hit=front&(abs(det)>1e-10)&(weight.min(1)>=-1e-8)
  ids=np.flatnonzero(hit)
  if not len(ids):raise ValueError(f'actual visible material point not identified: {name}')
  j=ids[np.argmax(np.sum(weight[ids]*depth[f[ids]],axis=1))]
  b=weight[j];P=b@w[f[j]]
  rec.append({'name':name,'sourceFullFilmXY':p.tolist(),'sourceCropXY':q.tolist(),'actualTriangle':int(j),'actualWeldedIndices':f[j].tolist(),'barycentric':b.tolist(),'oldActualH':P.tolist()})
 return rec
def vertex_normals(C,f,n):
 q=np.zeros((n,3),float)
 for k in range(3):np.add.at(q,f[:,k],C)
 return q/np.maximum(np.linalg.norm(q,axis=1)[:,None],1e-30)
def main():
 pa=argparse.ArgumentParser();pa.add_argument('--input',type=Path,required=True);pa.add_argument('--preflight',type=Path,required=True);pa.add_argument('--notes',type=Path,required=True);pa.add_argument('--out',type=Path,required=True);pa.add_argument('--prepare-only',action='store_true');a=pa.parse_args()
 prot=json.loads((D/'protocol.json').read_text());pre=json.loads(a.preflight.read_text());notes=json.loads(a.notes.read_text())
 for k,p in [('glb',a.input),('preflight',a.preflight),('e17Notes',a.notes)]:assert sha(p)==prot['input'][k],k
 j,b,P,F,N,UV=decode(a.input);assert P.shape==(5329,3) and F.shape==(10224,3)
 w,iv,f=weld(P,F);C,A,fn=normals(w,f);E,adj=edges(f);mid=w[E].mean(1);B=basis(w);en=envelope(w)
 anchors=anchor_rows(notes,pre,w,f,fn)
 # Linear equality of true barycentric material-point displacements.
 C0=np.array([np.asarray(x['barycentric'])@B[np.asarray(x['actualWeldedIndices'])] for x in anchors]);Z=null_space(C0,rcond=1e-9)
 assert len(Z.T)>0
 # Derivatives of original exactly indexed front graph; x,Y-down fixed.
 xy=w[:,[0,1]].copy();xy[:,1]*=-1;T=xy[f];M=T[:,1:]-T[:,:1];det=np.linalg.det(M)
 good=(fn[:,2]>.25)&(abs(det)>1e-8)
 edge=good[adj].all(1)&(envelope(mid)>.01)
 gp=np.zeros((len(f),2));gb=np.zeros((len(f),2,30));g=good
 gp[g]=np.linalg.solve(M[g],(w[f[g,1:],2]-w[f[g,:1],2])[...,None])[...,0]
 gb[g]=np.linalg.solve(M[g],B[f[g,1:]]-B[f[g,:1]])
 p=adj[edge];weight=np.linalg.norm(w[E[edge,1]]-w[E[edge,0]],axis=1);weight=np.sqrt(weight/weight.sum())
 anis=np.array([.6,1.])
 oldjump=gp[p[:,0]]-gp[p[:,1]];Ab=gb[p[:,0]]-gb[p[:,1]]
 J=(Ab*anis[None,:,None]*weight[:,None,None]).reshape(-1,30);target=-(oldjump*anis[None,:]*weight[:,None]).ravel()
 # Preserve prior train-view geometry support softly; no held shape or masks.
 sil=[]
 for y in pre['global_alignment']['train_yaws']:
  a0=np.radians(y);v=np.array([np.sin(a0),0,np.cos(a0)]);facing=fn@v>0
  cut=(facing[adj[:,0]]!=facing[adj[:,1]]) & (envelope(mid)>.001)
  if cut.any():sil.append(B[E[cut]].mean(1)*abs(np.sin(a0)))
 S=np.vstack(sil) if sil else np.empty((0,30));active=en>0
 # Predeclared normalized physical objective; no per-view target fitting.
 J0=J.copy();target0=target.copy()
 J=np.vstack([J,4*B[active]/np.sqrt(active.sum()),.4*np.eye(30)/np.sqrt(30),
              2*S/np.sqrt(len(S)) if len(S) else S])
 target=np.r_[target,np.zeros(len(J)-len(target))]
 pre_report={'actualModelSHA256':sha(a.input),'actualInputVertices':len(P),'weldedVertices':len(w),'actualTriangles':len(f),'activePhysicalPositions':int(active.sum()),'edgeRows':int(edge.sum()),'trainSupportRows':int(len(S)),'controls':30,'anchorCount':len(anchors),'anchorRank':int(30-Z.shape[1]),'nullspace':int(Z.shape[1]),'actualAnchorSourceFrame':0,'allAnchorsMapped':True,'scope':'Actual source 2D observations mapped to original frontmost physical carrier triangle; not anatomical 3D truth. Fit consumes original GLB, train registration and source f000 annotations only. No acquisition/held image read.'}
 a.out.mkdir(parents=True,exist_ok=True)
 if a.prepare_only:
  dump(a.out/'preflight-fit.json',pre_report);dump(a.out/'anchor-map-private.json',anchors);print(pre_report);return
 lock=json.loads((a.out/'fit-lock.json').read_text())
 for name,h in lock['sourceHashes'].items():assert sha(D/name)==h
 assert sha(a.out/'preflight-fit.json')==lock['preflightSHA256'] and sha(a.out/'anchor-map-private.json')==lock['anchorMapSHA256']
 assert pre_report==json.loads((a.out/'preflight-fit.json').read_text())
 assert anchors==json.loads((a.out/'anchor-map-private.json').read_text())
 assert not (a.out/'candidate-fair.glb').exists()
 started=time.monotonic()
 # One solve in null space, bound by a single non-adaptive scale.
 c=Z@np.linalg.lstsq(J@Z,target,rcond=None)[0];delta=B@c
 limit=prot['geometry']['maximumAbsoluteDepthOffsetH'];scale=min(1.,limit/max(np.abs(delta).max(),1e-30));c*=scale;delta=B@c
 w1=w.copy();w1[:,2]+=delta;w1=w1.astype(np.float32).astype(float);P1=w1[iv].astype(np.float32)
 assert np.array_equal(P1[:,:2],P[:,:2]) and np.array_equal(P1[~active[iv]],P[~active[iv]])
 C1,A1,fn1=normals(w1,f);moved=np.any(w1!=w,axis=1);aff=np.zeros(len(w),bool);aff[np.unique(f[moved[f].any(1)])]=True
 # Shortest rotation transports original stored smooth normal, without replacing
 # unchanged normal field or applying any view-dependent style.
 aN=vertex_normals(C,f,len(w));bN=vertex_normals(C1,f,len(w));v=np.cross(aN,bN);dot=np.sum(aN*bN,axis=1);assert dot[aff].min()>-.99
 n=N.astype(float);m=aff[iv];rr=v[iv[m]];dd=dot[iv[m]]
 n1=n[m]+np.cross(rr,n[m])+np.cross(rr,np.cross(rr,n[m]))/(1+dd[:,None])
 n1/=np.linalg.norm(n1,axis=1)[:,None];N1=N.copy();N1[m]=n1.astype(np.float32)
 buf=bytearray(b);pr=j['meshes'][0]['primitives'][0];pi=pr['attributes']['POSITION'];ni=pr['attributes']['NORMAL']
 accessor(j,buf,pi)[:]=P1;accessor(j,buf,ni)[:]=N1;j['accessors'][pi]['min']=P1.min(0).tolist();j['accessors'][pi]['max']=P1.max(0).tolist()
 glb_write(a.out/'candidate-fair.glb',j,buf)
 ad=[]
 for anchor in anchors:
  p=np.asarray(anchor['actualWeldedIndices']);q=np.asarray(anchor['barycentric']);d=q@(w1[p]-w[p]);ad.append(float(np.linalg.norm(d)))
 receipt={**pre_report,'candidateSHA256':sha(a.out/'candidate-fair.glb'),'coefficientsH':c.reshape(5,6).tolist(),'boundScale':float(scale),
 'actualMaximumDeltaH':float(np.abs(P1[:,2].astype(float)-P[:,2]).max()),'movedRawVertices':int(np.any(P1!=P,axis=1).sum()),'updatedRawNormals':int(np.any(N1!=N,axis=1).sum()),
 'analyticAnchorMaxAbsH':float(np.abs(C0@c).max()),'actualBarycentricAnchorMaxH':float(max(ad)),
 'oldPhysicalSlopeJumpWeightedRMS':float(np.sqrt(np.mean(target0**2)*len(target0))), # normalized by edge weights
 'newPhysicalSlopeJumpWeightedRMS':float(np.linalg.norm(J0@c-target0)),
 'minimumOriginalNewFacetDot':float(np.min(np.sum(fn*fn1,axis=1))),'minimumAreaRatio':float((A1/A).min()),'actualRuntimeSeconds':time.monotonic()-started,
 'allNonSupportPExact':True,'allOutsideNormalFanExact':bool(np.array_equal(N1[~m],N[~m]))}
 dump(a.out/'fit-receipt.json',receipt);print(receipt)
if __name__=='__main__':main()
