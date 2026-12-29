"""Actual native material-domain chart + visibility-qualified source-observed correspondence, no fitting."""
import numpy as np,collections,json,ctypes as C
from pathlib import Path
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
D=Path(__file__).resolve().parent
S=640;SPAN=.36;CENTER=np.array([0,.710,.015]);YAW=np.arange(0,360,30.)
NAMES=['Skirt','Panties','Cloth','Socks','SiroinoSotai_PC']
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def bnd_edges(F):
 c=collections.Counter(tuple(sorted((int(i),int(j))))for t in F for i,j in zip(t,np.roll(t,-1)))
 return np.array([e for e,v in c.items()if v==1]),c
def cycles(E,N):
 d=collections.defaultdict(list)
 for i,j in E:d[i].append(j);d[j].append(i)
 assert all(len(v)==2 for v in d.values())
 result=[];rem=set(d)
 while rem:
  i=min(rem);q=[i];last=None
  while True:
   nxt=next(v for v in d[q[-1]]if v!=last)
   if nxt==i:break
   last=q[-1];q.append(nxt)
  rem-=set(q);result.append(np.array(q))
 return result
def path_lengths(p):
 l=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()];return l/l[-1]
def domain():
 a=np.load(D/'private-native-source.npz');P=a['Skirt_P'];F=a['Skirt_F'];uv=a['Skirt_UV'][:,:,0];raw=F.ravel();U=uv.reshape(-1,2)
 pair=np.c_[raw,np.round(U,10)];vals,ii,ii2=np.unique(pair,axis=0,return_index=True,return_inverse=True);V=U[ii];f=ii2.reshape(-1,3);rawmap=raw[ii]
 E,_=bnd_edges(F);phys=cycles(E,len(P));assert sorted(map(len,phys))==[36,55];top,hem=sorted(phys,key=lambda z:-P[z,1].mean())
 # Actual UV disk boundary, split cut along 14 identical physical vertices.
 E,edges=bnd_edges(f);cs=cycles(E,len(V));assert len(cs)==1;c=cs[0];assert len(c)==36+55+2*13
 topm=np.isin(rawmap[c],top);hemm=np.isin(rawmap[c],hem)
 # Get ordered arcs bounded by native cut duplicates. Use physical top/hem loops only.
 def runs(mask):
  starts=np.flatnonzero(mask&~np.roll(mask,1));out=[]
  for i in starts:
   js=[]
   for k in range(len(mask)):
    j=(i+k)%len(mask)
    if not mask[j]:break
    js.append(j)
   out.append(np.array(js))
  assert len(out)==1
  return out[0]
 tu=c[runs(topm)];hu=c[runs(hemm)]
 assert len(tu)==37 and len(hu)==56
 assert rawmap[tu[0]]==rawmap[tu[-1]] and rawmap[hu[0]]==rawmap[hu[-1]]
 if V[tu[0],0]>V[tu[-1],0]:tu=tu[::-1]
 if V[hu[0],0]>V[hu[-1],0]:hu=hu[::-1]
 # Find the two cut paths linking corresponding top and hem corners in original UV disk.
 d=collections.defaultdict(list)
 for i,j in E:d[i].append(j);d[j].append(i)
 def walk(start,target,other):
  line=[start];prev=other
  for k in range(len(c)):
   nxt=next(x for x in d[line[-1]]if x!=prev)
   if nxt==target:return np.array(line+[nxt])
   prev=line[-1];line.append(nxt)
  raise RuntimeError('cut path fails')
 left=walk(tu[0],hu[0],tu[1]);right=walk(tu[-1],hu[-1],tu[-2]);assert len(left)==len(right)==14 and np.array_equal(rawmap[left],rawmap[right])
 # Positive harmonic rectangle parameterization from UV edge arclength only; native physical seam coordinates shared.
 XY=np.full((len(V),2),np.nan);XY[tu]=np.c_[path_lengths(V[tu]),np.zeros(len(tu))];XY[hu]=np.c_[path_lengths(V[hu]),np.ones(len(hu))]
 vv=(path_lengths(V[left])+path_lengths(V[right]))/2;XY[left]=np.c_[np.zeros(len(left)),vv];XY[right]=np.c_[np.ones(len(right)),vv]
 assert np.isfinite(XY[c]).all()
 ed=np.array(list(edges),int);w=1/np.maximum(np.linalg.norm(V[ed[:,0]]-V[ed[:,1]],axis=1),1e-8)
 G=coo_matrix((np.r_[w,w],(np.r_[ed[:,0],ed[:,1]],np.r_[ed[:,1],ed[:,0]])),shape=(len(V),len(V))).tocsr();L=diags(np.array(G.sum(1)).ravel())-G
 free=np.flatnonzero(~np.isfinite(XY[:,0]));XY[free]=spsolve(L[free][:,free].tocsc(),-L[free][:,c]@XY[c]);assert np.isfinite(XY).all()
 tri=XY[f];v1=tri[:,1]-tri[:,0];v2=tri[:,2]-tri[:,0];det=v1[:,0]*v2[:,1]-v1[:,1]*v2[:,0];assert (det>0).all()or(det<0).all(),(det.min(),det.max(),np.sum(det>0))
 X=np.zeros((len(P),2));X[rawmap]=XY;assert np.max(np.linalg.norm((X[rawmap]-XY)*np.array([0,1]),axis=1))<1e-12
 # Boundary function data can use original physical waist/hem from known source supports only.
 def periodic(arc):
  return XY[arc,0],P[rawmap[arc]],rawmap[arc]
 tU,tP,tI=periodic(tu);hU,hP,hI=periodic(hu)
 return a,X,{'topU':tU,'topP':tP,'topI':tI,'hemU':hU,'hemP':hP,'hemI':hI}, {'cut_chart_V':len(V),'physical_V':len(P),'seam_duplicate_pairs':len(left),'top_V':len(top),'hem_V':len(hem),'chart_min_abs_double_area':float(np.min(np.abs(det))),'chart_area_sign':int(np.sign(det[0])),'uv_boundary_V':len(c),'chart_nonpositive_relative':int((np.sign(det)!=np.sign(det[0])).sum())},XY,f
def basis(yaw,tilt=0):
 y,t=np.deg2rad([yaw,tilt]);near=np.array([np.sin(y)*np.cos(t),np.sin(t),np.cos(y)*np.cos(t)]);r=np.array([np.cos(y),0,-np.sin(y)]);return np.stack((r,np.cross(near,r),near),axis=1)
def project(P,B):
 U=(P-CENTER)@B;U[:,:2]*=S/SPAN;U[:,1]*=-1;U[:,:2]+=S/2;return U
def source_context(a):
 P=[];F=[];owner=[];off=0
 for k,n in enumerate(NAMES):
  p=a[n+'_P'];f=a[n+'_F'];P.append(p);F.append(f+off);owner.append(np.full(len(f),k,int));off+=len(p)
 return np.vstack(P),np.vstack(F),np.concatenate(owner)
def exact_visibility(P,F,owner,pts,mark,B):
 X=project(P,B);Q=project(pts,B);T=X[F];N=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=unit(N);res=[]
 for i,pt in enumerate(Q):
  x,y,z=pt;lo=T[:,:,:2].min(1);hi=T[:,:,:2].max(1);ix=np.flatnonzero((lo[:,0]<=x+1e-7)&(hi[:,0]>=x-1e-7)&(lo[:,1]<=y+1e-7)&(hi[:,1]>=y-1e-7))
  tt=T[ix];d=tt[:,1,:2]-tt[:,0,:2];e=tt[:,2,:2]-tt[:,0,:2];a0=pt[:2]-tt[:,0,:2];det=d[:,0]*e[:,1]-d[:,1]*e[:,0]
  good=np.abs(det)>1e-10;u=np.divide(a0[:,0]*e[:,1]-a0[:,1]*e[:,0],det,out=np.zeros_like(det),where=good);v=np.divide(d[:,0]*a0[:,1]-d[:,1]*a0[:,0],det,out=np.zeros_like(det),where=good)
  hit=good&(u>=-1e-7)&(v>=-1e-7)&(u+v<=1+1e-7)
  dep=tt[:,0,2]+u*(tt[:,1,2]-tt[:,0,2])+v*(tt[:,2,2]-tt[:,0,2]);ok=hit&(dep>=z-.0003)
  if not hit.any():res.append(False);continue
  top=dep[hit].max();face=ix[hit&(dep>=top-.0003)]
  # At least one actual incident front-facing face. Other ownership at same depth is ambiguous.
  own=ix[ok&(owner[ix]==0)&(np.any(F[ix]==mark[i],axis=1))]
  vis=(top-z<=.0003 and z-top<=.0003 and len(own)>0 and np.any(np.abs(N[own]@B[:,2])>=.20) and np.all(owner[face]==0))
  res.append(bool(vis))
 return np.array(res)
def main():
 a,X,b,stats,XY,f=domain();P=a['Skirt_P'];i0=np.unique(np.r_[b['topI'],b['hemI']]);free=np.setdiff1d(np.arange(len(P)),i0)
 # Prospective selection from actual chart coordinates only. 24 angular stations × 5 axial levels.
 targets=np.array([[(k+.5)/24,v]for v in (.18,.36,.54,.72,.87)for k in range(24)]);dist=(np.minimum(abs(X[free][None,:,0]-targets[:,None,0]),1-abs(X[free][None,:,0]-targets[:,None,0]))**2+(X[free][None,:,1]-targets[:,None,1])**2);nearest=np.argmin(dist,axis=1);marks=np.unique(free[nearest]);assert len(marks)>=90
 Q,T,owner=source_context(a);cams=np.array([basis(y)for y in YAW]);xy=[];vis=[]
 for B in cams:
  xy.append(np.round(project(P[marks],B)[:,:2]));vis.append(exact_visibility(Q,T,owner,P[marks],marks,B))
 xy=np.array(xy,dtype=float);vis=np.array(vis);obs=np.full_like(xy,np.nan);obs[vis]=xy[vis]
 good=[];err=[];details=[];fit=[];resid=[]
 for i in range(len(marks)):
  ix=np.flatnonzero(vis[:,i]);n=len(ix);A=np.vstack([np.stack((B[:,0],-B[:,1]))for B in cams[ix]])if n else np.zeros((0,3));bb=((obs[ix,i]-S/2)*SPAN/S).ravel();s=np.linalg.svd(A,compute_uv=False)if n else []
  if n<2 or len(s)<3 or s[-1]<.35:continue
  p=np.linalg.lstsq(A,bb,rcond=None)[0]+CENTER;rm=float(np.sqrt(np.mean((A@(p-CENTER)-bb)**2))*S/SPAN);d=float(np.linalg.norm(p-P[marks[i]])*1000)
  if rm>1.2:continue
  good.append(i);fit.append(p);err.append(d);resid.append(rm);details.append({'chart_mark_id':int(marks[i]),'actual_view_count':n,'sv_min':float(s[-1]),'condition':float(s[0]/s[-1]),'2d_train_RMS_px':rm,'evaluator_only_true_3d_error_mm':d})
 good=np.array(good,int);ids=marks[good]
 stats|={'selection':'actual native cut UV harmonic chart only, 24×5 lattice, nearest native nonboundary constraints; real oracle marker identities not automatic correspondence','unique_proposed':len(marks),'qualified':len(good),'qualified_fraction':float(len(good)/len(marks)),'all_visible_2d_marks':int(vis.sum()),'qualified_2d_marks':int(vis[:,good].sum()),'source_view_counts':dict(zip(map(str,YAW),map(int,vis.sum(1)))),'fit_view_count_per_qualified':[int(vis[:,good].sum(0).min()),int(vis[:,good].sum(0).max())] if len(good)else [],'actual_marker_triang_error_mm':{'max':max(err),'mean':float(np.mean(err)),'p95':float(np.percentile(err,95))}if len(err)else {},'actual_train_reprojection_px_max':max(resid)if len(resid)else None,'gate':len(good)/len(marks)>=.80 and len(good)>=90 and max(err,default=999)<=.8,'details':details}
 (D/'chart-and-visible-qualification.json').write_text(json.dumps(stats,indent=2)+'\n')
 np.savez_compressed(D/'private-chart-fit-input.npz',chart=X,marks=ids,mark_pos=np.array(fit),views=cams,yaw=YAW,observed_xy=obs[:,good],visible=vis[:,good],**b)
 # Real source-visible marker raster/actual parameter chart, train cameras only.
 fig,axes=plt.subplots(2,7,figsize=(17,5.5),layout='constrained');axes=axes.ravel();ax=axes[0];ax.add_collection(LineCollection(XY[f][:,[0,1,2,0]],linewidths=.22,colors='#697887'));ax.scatter(X[marks,0],X[marks,1],s=8,c='gray');ax.scatter(X[ids,0],X[ids,1],s=11,c='#c32645');ax.set(xlim=(-.02,1.02),ylim=(-.03,1.03),title='Actual material chart / oracle IDs');ax.set_aspect('equal')
 lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 ptr=lambda x:C.c_void_p(x.ctypes.data)
 T=np.ascontiguousarray(T,'i4');owner=np.ascontiguousarray(owner,'i4');N0=np.cross(Q[T[:,1]]-Q[T[:,0]],Q[T[:,2]]-Q[T[:,0]]);N=np.zeros_like(Q)
 for k in range(3):np.add.at(N,T[:,k],N0)
 N=unit(N);N0=unit(N0);L=unit(np.array([-.4,.65,1.]))
 for k,B in enumerate(cams):
  ax=axes[k+1];XX=np.ascontiguousarray(project(Q,B),'f8');nn=np.ascontiguousarray(N@B);fn=np.ascontiguousarray(N0@B);dep=np.full((S,S),-np.inf);own=np.full((S,S),-1,'i4');fa=own.copy();im=[np.full((S,S),245,'u1')for _ in range(3)]
  lib.raster(S,ptr(XX),ptr(nn),ptr(fn),ptr(T),len(T),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(own),ptr(fa),*[ptr(t)for t in im])
  ax.imshow(im[0],cmap='gray',vmin=0,vmax=255);q=obs[k,good];ax.scatter(q[:,0],q[:,1],s=7,c='#ff3355');ax.axis('off');ax.set_title(f'{YAW[k]:.0f}° | {int(vis[k,good].sum())}')
 axes[-1].axis('off');fig.suptitle(f'Actual CC0 Sick skirt source-only visibility: {len(good)}/{len(marks)} candidate markers; no reconstruction or held views')
 fig.savefig(D/'actual-visible-chart-qualification.png',dpi=130)
 print(json.dumps({k:v for k,v in stats.items()if k!='details'},indent=2))
if __name__=='__main__':main()
