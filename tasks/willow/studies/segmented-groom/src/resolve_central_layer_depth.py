"""Exact piecewise-linear XY overlap depth envelopes for independently
layered original hair sheets. For each projected triangular intersection,
the linear z-depth difference is maximized at convex polygon vertices.
Child moves only anterior (world +Z), at fixed X/Y, by smooth rowwise
clearance. Root attachment is exact; no generated-image depth, no cap.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
P=Path(__file__).resolve().parent.parent;D=P/'dist';q=json.loads((D/'groom-G28-pre.json').read_text());m=q['meshes'];author=json.loads((D/'groom-G28-pre-authoring.json').read_text());ar={r['name']:r for r in author['parts']};gap=.0015
def cross2(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
def clip(subject,clipper):
 # Convex polygon clipping; triangle winding made consistently CCW.
 if cross2(clipper[1]-clipper[0],clipper[2]-clipper[0])<0:clipper=clipper[::-1]
 out=list(subject)
 for i in range(3):
  if not out:break
  a,b=clipper[i],clipper[(i+1)%3];edge=b-a;inp=out;out=[];p=inp[-1];dp=cross2(edge,p-a)
  for z in inp:
   dz=cross2(edge,z-a);pin=dp>=-1e-12;zin=dz>=-1e-12
   if pin!=zin and abs(dp-dz)>1e-16:out.append(p+(z-p)*(dp/(dp-dz)))
   if zin:out.append(z)
   p=z;dp=dz
 return np.asarray(out)
def bary(p,tri):
 a,b,c=tri;den=cross2(b-a,c-a)
 u=cross2(p-a,c-a)/den;v=cross2(b-a,p-a)/den;return np.c_[1-u-v,u,v]
def need(child,parent):
 p=np.asarray(child['P'],float);f=np.asarray(child['F'],int);a=p[f];q=np.asarray(parent['P'],float);g=np.asarray(parent['F'],int);b=q[g];A=a[:,:,:2];B=b[:,:,:2];amin=A.min(1);amax=A.max(1);bmin=B.min(1);bmax=B.max(1);valid_b=np.abs(cross2(B[:,1]-B[:,0],B[:,2]-B[:,0]))>1e-12;n=child['rings'];d=np.zeros(n);tests=0;hits=0;worst=[]
 for j,t in enumerate(A):
  if abs(cross2(t[1]-t[0],t[2]-t[0]))<=1e-12:continue
  ii=np.where(valid_b & ((bmax>=amin[j])&(bmin<=amax[j])).all(1))[0]
  for k in ii:
   tests+=1;poly=clip(t,B[k]);
   if len(poly)<3:continue
   ac=bary(poly,t);bc=bary(poly,B[k]);zc=ac@a[j,:,2];zp=bc@b[k,:,2]
   # At a root/tip exact shared point, preserve natural contact, not gaps.
   mov=(f[j]>0)&(f[j]<len(p)-1);den=ac[:,mov].sum(1);ok=den>1e-6
   if not ok.any():continue
   delta=max(0.,float(np.max((zp[ok]-zc[ok])/den[ok]+gap)))
   if delta<1e-6:continue
   hits+=1;worst.append(delta)
   for ix in f[j,mov]:d[(ix-1)//12]=max(d[(ix-1)//12],delta)
 # Since each movable vertex in the child triangle receives at least the
 # analytic polygon-maximum delta, affine interpolation is a valid bound
 # across that triangle. Smooth the envelope upward only, never below need.
 smooth=np.maximum(d,gaussian_filter1d(d,.9,mode='nearest'));smooth=np.maximum(smooth,np.r_[0,d[:-1]]*.50);smooth=np.maximum(smooth,np.r_[d[1:],0]*.50)
 return smooth,dict(candidate_pairs=tests,positive_overlap_pairs=hits,max_required_m=max(worst+[0.]),row_offsets_m=smooth.tolist())
records=[]
for child_code,parent_code in [('R6','R3'),('U1','R6'),('U2','R6'),('B6','B4'),('B6','B3')]:
 child=next(x for x in m if x['name'].startswith(child_code));parent=next(x for x in m if x['name'].startswith(parent_code));d,r=need(child,parent);print(child_code,parent_code,r['max_required_m'],np.round(d,4),flush=True)
 if max(d)>.042:raise ValueError('Layer depth correction exceeds bounded local geometry allowance')
 p=np.asarray(child['P'],float);p[1:-1,2]+=np.repeat(d,12);child['P']=p.tolist();r.update({'child':child['name'],'parent':parent['name'],'fixed_root_and_tip':True,'source':'actual piecewise linear XY triangle intersection depth envelope; positive Z sheet separation only'});ar[child['name']]['layer_clearance']=r;records.append(r)
q['schema']='willow-segmented-groom.v28';q['design']+=' Exact actual overlapping XY triangle-depth envelope, physical anterior separation on directed short-top/lower sheet ordering; no geometry changed outside affected layered clumps.';author['source']=q['design'];out=D/'groom-G28.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G28-authoring.json').write_text(json.dumps(author,indent=2)+'\n');(D/'G28-center-layer-clearance-receipt.json').write_text(json.dumps({'input_sha256':hashlib.sha256((D/'groom-G28-pre.json').read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'gap_m':gap,'bound_m':.042,'records':records,'notes':'Actual independent geometry, root/tip retained, source-visible XY unchanged, subsequent exact self/head/interclump and stock silhouette checks required.'},indent=2)+'\n')
