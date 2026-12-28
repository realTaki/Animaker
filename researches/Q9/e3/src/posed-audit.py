"""Actual standard-loader pose matrices + direct decode of original skin
attributes. Strict triangle crossing and fixed actual vertex↔triangle samples."""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from glb_io import GLB
from prepare import ROLE,gridmap
D=Path(__file__).parent;R=Path(os.environ['E3_REPO'])
sys.path.insert(0,str(R/'base/qa'))
from strict_crossing_gate import exact,cross_exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def stats(a):return np.percentile(a,[0,50,95,100]).tolist()
def combine(g,nodes,role,T,skip_selected=False):
 PP=[];FF=[];LL=[];base=0
 for j in nodes:
  v=g.world(j);f=g.faces(j);ids=np.arange(len(f))
  if j==role['node']:
   if skip_selected:f=f[T:];ids=ids[T:]
   else:raise ValueError('selected panel must be excluded')
  PP.append(v);FF.append(f+base);LL.append(np.column_stack([np.full(len(f),j),ids]));base+=len(v)
 return np.vstack(PP),np.vstack(FF),np.vstack(LL)
def contact(v,f,b,c,labels):
 tr=b[c];sel=((tr.max(1)>=v.min(0))&(tr.min(1)<=v.max(0))).all(1)
 if not sel.any():return []
 z=cross_exact(v,f,b,c,selected_b=sel);return np.column_stack([z[:,0],labels[z[:,1]]]).tolist()
def distances(x,t):
 # Exact Euclidean point-to-triangle distance; include interior orthogonal
 # projection or closest of three closed edges (degenerate triangles okay).
 a=t[:,0];b=t[:,1];c=t[:,2];u=b-a;v=c-a;w=x-a
 uu=np.einsum('ij,ij->i',u,u);uv=np.einsum('ij,ij->i',u,v);vv=np.einsum('ij,ij->i',v,v);uw=np.einsum('ij,ij->i',u,w);vw=np.einsum('ij,ij->i',v,w);det=uu*vv-uv*uv
 t1=np.divide(uw*vv-vw*uv,det,out=np.zeros(len(det)),where=det>1e-24);t2=np.divide(vw*uu-uw*uv,det,out=np.zeros(len(det)),where=det>1e-24)
 in0=(t1>=0)&(t2>=0)&(t1+t2<=1)&(det>1e-24);plane=np.linalg.norm(x-(a+t1[:,None]*u+t2[:,None]*v),axis=1);plane[~in0]=np.inf
 out=plane
 for a,b in [(a,b),(b,c),(c,a)]:
  d=b-a;u=np.sum(d*(x-a),1)/np.maximum(np.sum(d*d,1),1e-30);u=np.clip(u,0,1);out=np.minimum(out,np.linalg.norm(x-(a+u[:,None]*d),axis=1))
 return out
def nearest(p,b,c):
 tr=b[c];cc=tr.mean(1);rad=np.linalg.norm(tr-cc[:,None],axis=2).max(1);tree=cKDTree(cc);rmax=rad.max();_,near=tree.query(p,k=min(16,len(tr)));out=[]
 for x,ids in zip(p,near):
  cand=np.atleast_1d(ids);m=float(distances(x,tr[cand]).min());k=np.array(tree.query_ball_point(x,m+rmax+1e-10),int);k=k[np.linalg.norm(cc[k]-x,axis=1)-rad[k]<=m+1e-10]
  out.append(float(min(m,distances(x,tr[k]).min() if len(k) else m)))
 return np.asarray(out)
def groups(pairs):
 a={}
 for p,n,f in pairs:a[str(n)]=a.get(str(n),0)+1
 return a
out={}
# Running independently per role permits one result survive if second
# role capture or physical gate fails.
todo=sys.argv[1:] or list(ROLE)
for role in todo:
 r=ROLE[role];receipt=json.loads((D/f'{role}-actual.png.json').read_text());original=GLB(r['file']);m,rim,rh,ix,T=gridmap(original,r);i=r['node'];nu,nv=r['nu'],r['nv'];F=original.faces(i)[:T];f=np.searchsorted(ix,F)
 baseP=original.arr(original.prim(i)['attributes']['POSITION']).astype(float);unique,first,inv=np.unique(baseP[ix],axis=0,return_index=True,return_inverse=True);wf=inv[f]
 # Exact same fixed lattice IDs in both original layers, 9x9 per side;
 # descriptive vertex samples rather than full closest surface proof.
 ids=m.reshape(2,nv+1,nu+1)[:,np.rint(np.linspace(0,nv,9)).astype(int)][:,:,np.rint(np.linspace(0,nu,9)).astype(int)].ravel()
 rs={};base_by_pose={};maxmat=0.;maxsample=0.
 for j,A in enumerate(receipt['arms']):
  arm=A['arm'];file=r['file'] if arm=='A' else D/f'{role}-{arm}.glb';h=GLB(file);assert sha(file)==A['sha']
  local=h.arr(h.prim(i)['attributes']['POSITION']).astype(float);rows=[]
  for k,st in enumerate(A['states']):
   M=np.asarray(st['worldMatrices']).reshape(-1,4,4).transpose(0,2,1);M0=np.asarray(receipt['arms'][0]['states'][k]['worldMatrices']).reshape(-1,4,4).transpose(0,2,1);maxmat=max(maxmat,float(np.max(np.abs(M-M0))))
   h.cache={l:m0 for l,m0 in enumerate(M)}
   err=0.
   for s in st['samples']:
    v=h.world(s['node'])
    for z,x in s['v']:err=max(err,float(np.max(abs(v[z]-x))))
   maxsample=max(maxsample,err);assert err<5e-6,(role,arm,st['name'],err)
   p=h.world(i);panel=p[ix];wp=panel[first];weldgap=float(np.linalg.norm(panel-wp[inv],axis=1).max());selfp=exact(wp.astype(float),wf.astype(int),np.ones(len(wf),bool)).tolist();tri=wp[wf];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
   bs=combine(h,r['body'],r,T);ns=combine(h,r['neighbors'],r,T,skip_selected=True)
   b=contact(panel,f,*bs);n=contact(panel,f,*ns)
   samp=nearest(p[ids],bs[0],bs[1])*1000
   x={'name':st['name'],'actualSamplerPointErrorM':err,'rawSharedRimMaxPoseGapMm':weldgap*1000,'minimumTriangleAreaM2':float(area.min()),'degenerate':int((area<1e-14).sum()),'selfPairs':len(selfp),'bodyCrossPairs':len(b),'neighborCrossPairs':len(n),'bodyCrossByNode':groups(b),'neighborCrossByNode':groups(n),'bodyVertexTriangleDistanceSampleMm':stats(samp),'bodyVertexSampleCount':len(ids)}
   identity={'self':set(map(tuple,selfp)),'body':set(map(tuple,b)),'neighbor':set(map(tuple,n))}
   if arm=='A':base_by_pose[k]=identity
   else:
    x['newPairs']={t:len(z-base_by_pose[k][t]) for t,z in identity.items()};x['removedPairs']={t:len(base_by_pose[k][t]-z) for t,z in identity.items()}
   rows.append(x);print(role,arm,st['name'],'self/body/neighbor',len(selfp),len(b),len(n),'body gap min',round(samp.min(),3),'new',x.get('newPairs'),flush=True)
  rs[arm]={'actualGLBSHA':A['sha'],'states':rows}
 out[role]={'actualScreenshotSHA':sha(D/f'{role}-actual.png') if (D/f'{role}-actual.png').exists() else receipt['actualPNG'],'actualBrowserReceiptSHA':sha(D/f'{role}-actual.png.json'),'sameMatMaxError':maxmat,'standardLoaderSampleActualMaxErrorM':maxsample,'arms':rs}
 save(D/f'{role}-posed-audit.json',out[role])
