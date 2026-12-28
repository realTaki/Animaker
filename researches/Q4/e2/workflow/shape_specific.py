"""Separate actual source closed/smile envelopes; preserve exact shared rest.
Construct C once from frozen A geometry; no optimization or candidate selection."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label
from study import GLB,SIDES,KEYS,REF,sha,save,smooth,replacement

def source_profile(ref):
 rgb=np.asarray(Image.open(ref).convert('RGB'));ret={}
 for state,cell in [(3,1),(4,2)]:
  for side,(l,r,reverse) in enumerate([(200,323,True),(403,526,False)]):
   im=rgb[367:418,cell*724+l:cell*724+r];mask=im.max(2)<86;ll,n=label(mask,np.ones((3,3),int));c=np.bincount(ll.ravel());c[0]=0;good=ll==c.argmax();yy,xx=np.where(good);xmin,xmax=xx.min(),xx.max();x=[];values=[]
   for j in range(xmin,xmax+1):
    y=yy[xx==j]
    if len(y):x.append((j-xmin)/(xmax-xmin));values.append([float(y.min()),float(np.median(y)),float(y.max())])
   x=np.asarray(x);v=np.asarray(values)
   if reverse:x=1-x;ind=np.argsort(x);x=x[ind];v=v[ind]
   ret[(state,side)]=(x,v,110. if side==0 else 109.)
 return ret

def lane_coordinate(P,F):
 edges=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
 X=np.abs(P[:,0]);Y=P[:,1];a,b=edges.T;low=np.minimum(X[a],X[b]);high=np.maximum(X[a],X[b]);out=[]
 for x,y in zip(X,Y):
  valid=(x>=low-1e-12)&(x<=high+1e-12);aa=a[valid];bb=b[valid];den=X[bb]-X[aa];vertical=np.abs(den)<1e-12
  vals=np.r_[Y[aa[vertical]],Y[bb[vertical]],Y[aa[~vertical]]+(x-X[aa[~vertical]])/den[~vertical]*(Y[bb[~vertical]]-Y[aa[~vertical]])]
  lo,hi=vals.min(),vals.max();out.append(np.clip((y-lo)/max(hi-lo,1e-12),0,1))
 return np.asarray(out)

def depth(p,geom):
 # Actual XY ray hits on posed triangles (forward maximum), no hidden predicted support.
 best=np.full(len(p),np.nan)
 for v,f in geom:
  t=v[f];o=t[:,0,:2];a=t[:,1,:2]-o;b=t[:,2,:2]-o;det=a[:,0]*b[:,1]-a[:,1]*b[:,0];valid0=np.abs(det)>1e-15
  for j,x in enumerate(p[:,:2]):
   d=x-o;u=np.divide(d[:,0]*b[:,1]-d[:,1]*b[:,0],det,out=np.zeros_like(det),where=valid0);w=np.divide(a[:,0]*d[:,1]-a[:,1]*d[:,0],det,out=np.zeros_like(det),where=valid0)
   ok=valid0&(u>=-1e-7)&(w>=-1e-7)&(u+w<=1+1e-7)
   if ok.any():
    z=t[:,0,2]+u*(t[:,1,2]-t[:,0,2])+w*(t[:,2,2]-t[:,0,2]);vmax=z[ok].max()
    best[j]=vmax if not np.isfinite(best[j]) else max(best[j],vmax)
 return best

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args();d=a.run;assert sha(d/'freeze.json')=='92ac92ddef422b37bc41992a549b8c29859aca0eba4e030e79919130ef8c69bc' and sha(a.reference)==REF
 assert sha(d/'decoded/result.json')=='d7038ff179b72ac7764a95495b3aa130d889da5d40d47b3ea3ca1b3ce4179b82'
 fr=json.loads((d/'freeze.json').read_text());g=GLB(d/'B.glb');aa=GLB(d/'A.glb');raw=np.load(d/'decoded/private-pose-audit.npz');cache={};obs=source_profile(a.reference);rows=[]
 for side,ids in enumerate(SIDES):
  _,up,lo,op,water,l1,l2,l3,lash=ids;F=raw[f'F{side}'];A=raw[f'A{side}'];S=A.copy();lane=lane_coordinate(A[0],F);xmin,xmax=np.min(np.abs(A[0,:,0])),np.max(np.abs(A[0,:,0]));rel=(np.abs(A[0,:,0])-xmin)/(xmax-xmin)
  lid=raw[f'common{up}'];width=np.max(np.abs(lid[0,:49,0]))-np.min(np.abs(lid[0,:49,0]));old_n=fr['split'][side]['B_nodes'];counts=fr['split'][side]['triangles']
  # Both source panels are symmetrical; preserve actual eye-side identity. source screen left is negative world X in front, source screen right positive.
  sr=1 if np.mean(A[0,:,0])>0 else 0
  target_y={}
  for k in [3,4]:
   u,v,span=obs[(k,sr)];top,mid,bot=[np.interp(rel,u,v[:,c]) for c in range(3)];offset=(mid-(top+(bot-top)*(1-lane)))*width/span
   x=np.abs(lid[k,:49,0]);y=lid[k,:49,1];sort=np.argsort(x);rail=np.interp(np.abs(A[k,:,0]),x[sort],y[sort])
   target_y[k]=rail+offset
   rows.append({'side':side,'state':k,'source_span_px':span,'observed_columns':len(u),'source_thickness_px_min_med_max':[float(np.min(v[:,2]-v[:,0])),float(np.median(v[:,2]-v[:,0])),float(np.max(v[:,2]-v[:,0]))],'target_relative_y_span_mm':float((offset.max()-offset.min())*1000)})
  for k in [1,2,3,4]:
   if k==4:S[k,:,1]=target_y[4]
   else:S[k,:,1]=A[k,:,1]+smooth(k/3)*(target_y[3]-A[3,:,1])
   geom=[(raw[f'common{i}'][k],raw[f'commonF{i}']) for i in [up,lo,op,water,l1,l2,l3]]
   oldz=depth(A[k],geom);newz=depth(S[k],geom);ok=np.isfinite(oldz)&np.isfinite(newz);clearance=np.clip(A[k,:,2]-oldz,.00018,.00090);S[k,ok,2]=newz[ok]+clearance[ok]
   rows.append({'side':side,'key':k,'actual_depth_supported_vertices':int(ok.sum()),'vertices':len(ok),'max_abs_y_shift_mm':float(np.max(np.abs(S[k,:,1]-A[k,:,1]))*1000),'max_abs_z_shift_mm':float(np.max(np.abs(S[k,:,2]-A[k,:,2]))*1000)})
  start=0
  for ni,count in zip(old_n,counts):
   z=F[start:start+count];vi=np.unique(z);local=np.searchsorted(vi,z);node=replacement(g,ni,S[:,vi],local,aa.prim(fr['split'][side]['A_node'])['material'],g.j['nodes'][ni]['name']);g.j['nodes'][ni]=node;start+=count
  cache[f'C{side}']=S
 out=d/'C.glb';g.write(out);np.savez_compressed(d/'private-C-build.npz',**cache)
 save(d/'C-freeze.json',{'A_B_freeze_sha':sha(d/'freeze.json'),'first_actual_decoded_result_sha':sha(d/'decoded/result.json'),'reference_sha':REF,'protocol_sha':sha(Path(__file__).with_name('protocol-C.md')),'source_sha':sha(__file__),'C_glb_sha':sha(out),'private_build_sha':sha(d/'private-C-build.npz'),'source_observation_and_support':rows})
 print((d/'C-freeze.json').read_text())
if __name__=='__main__':main()
