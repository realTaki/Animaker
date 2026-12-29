"""Held native geometry only after candidate freeze. Exact rest source/context, true perspective masks and depth."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
import render
D=Path(__file__).resolve().parent;E=Path(sys.argv[1]);R=Path(sys.argv[2]);AB=Path(sys.argv[3]);sys.path.insert(0,str(R/'base/qa'));sys.path.insert(0,str(AB))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
# Existing exact sampled true point-to-triangle and facet normals.
sp=importlib.util.spec_from_file_location('ds',AB/'evaluate-recover.py');ds=importlib.util.module_from_spec(sp)
old=sys.argv;sys.argv=[sys.argv[0],str(R)];sp.loader.exec_module(ds);sys.argv=old
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def prep(P,F,yaw,pitch,scale,S=512,owner=None):
 B=render.basis(yaw,pitch);Q=P@B;z=3-Q[:,2];assert z.min()>.01;Fo=3/scale
 X=np.ascontiguousarray(np.c_[S/2+Fo*Q[:,0]/z,S/2-Fo*Q[:,1]/z,1/z]);F=np.ascontiguousarray(F,'i4')
 cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for k in range(3):np.add.at(N,F[:,k],cr)
 nn=np.ascontiguousarray(render.unit(N)@B);fn=np.ascontiguousarray(render.unit(cr)@B);light=render.unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();O=np.ascontiguousarray(np.ones(len(F),'i4')if owner is None else owner,'i4');im=[np.full((S,S),245,'u1')for _ in range(3)]
 render.lib().raster(S,render.ptr(X),render.ptr(nn),render.ptr(fn),render.ptr(F),len(F),render.ptr(O),render.ptr(light),.38,.62,.62,.57,render.ptr(dep),render.ptr(ids),render.ptr(face),*[render.ptr(a)for a in im])
 return ids==1,im[0],im[2],ids,dep,face,render.unit(cr)
def surface(a,af,b,bf,seed):
 rng=np.random.default_rng(seed);p,pn=ds.norm_samples(a,af,rng,n=8192);q,qn=ds.norm_samples(b,bf,rng,n=8192);u,un=ds.near_n(p,pn,b,bf);v,vn=ds.near_n(q,qn,a,af);both=np.r_[u,v];ang=np.r_[un,vn]
 return {'source_to_candidate_RMS_mm':float(np.sqrt((u*u).mean())),'candidate_to_source_RMS_mm':float(np.sqrt((v*v).mean())),'bidirectional_RMS_mm':float(np.sqrt((both*both).mean())),'source_to_candidate_p95_mm':float(np.quantile(u,.95)),'candidate_to_source_p95_mm':float(np.quantile(v,.95)),'mean_direction_p95_mm':float((np.quantile(u,.95)+np.quantile(v,.95))*.5),'mean_normal_deg':float(ang.mean()),'p95_normal_deg':float(np.quantile(ang,.95)),'samples_per_direction':8192}
def score(a,b):
 e=a&~binary_erosion(a);f=b&~binary_erosion(b)
 return {'IoU':float((a&b).sum()/(a|b).sum()),'contour_px':float((distance_transform_edt(~e)[f].mean()+distance_transform_edt(~f)[e].mean())/2)}
def top(P,F):
 a=ds.top(P,F);vol=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6;a['signed_volume_mm3']=float(vol*1e9);return a
def main():
 st=time.monotonic();assert (D/'candidate-freeze.sha256').exists();q=json.load(open(E/'qualification-result-private.json'));assert sha(E/'private-truth/native-source.npz')==q['source_private_sha']
 a=np.load(E/'private-truth/native-source.npz');center=np.array(q['camera']['center']);scale=q['camera']['span_m']/512
 # Native original model orientation and true source private geometry evaluator only.
 P=a['target_P']-center;F=a['target_F'];CP=a['full_P']-center;CF=a['full_F'][a['owner']!=1]
 # A/B stored in upstream front=0 rotated +180 relative original native +Z; convert back to actual source local world.
 models={'source':(P,F)}
 for k in 'AB':
  g=PosedGLB(D/(k+'.glb'));prim=g.doc['meshes'][0]['primitives'][0];A=prim['attributes'];pa=g.array(A['POSITION']);fa=g.array(prim['indices']).reshape(-1,3).astype(int);uv=g.array(A['TEXCOORD_0']);src=np.load(D/(k+'-geometry-private.npz'))
  assert np.array_equal(pa,src['P'].astype('f4'))and np.array_equal(fa,src['F'])and np.array_equal(uv,src['UV'].astype('f4')) and np.array_equal(g.parts()[0].points,pa);assert np.isfinite(g.array(A['NORMAL'])).all()
  models[k]=(pa.astype(float)*[-1,1,-1],fa)
 views=[(15.9375,15),(75.9375,-18),(135.9375,20),(195.9375,-15),(255.9375,18),(315.9375,-20)]
 fit=json.load(open(D/'fit-receipt-private.json'));yy=models['A'][0][-2,1];span=fit['observed_vertical_span_mm'];rootcut=yy-.1*span/1000
 Eout=D/'evaluation-private';Eout.mkdir();out={'scope':'Actual original native known source evaluator only after candidate freeze; same six previously unacquired elevated perspective cameras; exact isolated geometry/context, no hidden depth fitting. Diagnostic shape rest, not role art/pose or texture reconstruction.','candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'held_native_views':views,'source_native_sha':q['source_sha'],'original_source_private_sha':q['source_private_sha'],'physical_budget':{},'actual_arms':{}}
 obs={};pairs={}
 for k,(p,f) in models.items():
  pp=np.asarray(exact(p,f,np.ones(len(f),bool))).reshape(-1,2);cc=np.asarray(cross_exact(p,f,CP,CF)).reshape(-1,2);off=p[f].mean(1)[cc[:,0],1]<rootcut;ids=set(cc[off,1].tolist());pairs[k]=ids
  row={'topology':top(p,f),'strict_self':len(pp),'strict_context_pairs':len(cc),'offroot_context_pairs':int(off.sum()),'offroot_context_face_ids_count':len(ids),'novel_offroot_context_ids_vs_source':len(ids-pairs['source'])}
  if k!='source':row['surface']=surface(P,F,p,f,20261229)
  if k=='B':row['novel_offroot_context_ids_vs_A']=len(ids-pairs['A'])
  np.savez_compressed(Eout/f'{k}-physical-private.npz',P=p,F=f,self_pairs=pp,context_pairs=cc,offroot=off)
  print(k,row.get('surface'),row['strict_self'],row['strict_context_pairs'],row['novel_offroot_context_ids_vs_source'],flush=True)
  vrows=[]
  for i,(yaw,pitch)in enumerate(views):
   mm,cl,wi,_,dep,face,N=prep(p,f,yaw,pitch,scale)
   for tag,img in [('mask',mm.astype('u1')*255),('clay',cl),('wire',wi)]:Image.fromarray(img).save(Eout/f'{k}-{i}-{tag}.png')
   ctx=prep(np.vstack([p,CP]),np.vstack([f,CF+len(p)]),yaw,pitch,scale,owner=np.r_[np.ones(len(f),int),np.zeros(len(CF),int)])
   cm,ccl,cwi,*_=ctx
   for tag,img in [('context-clay',ccl),('context-wire',cwi),('visible-patch',cm.astype('u1')*255)]:Image.fromarray(img).save(Eout/f'{k}-{i}-{tag}.png')
   if k=='source':obs[i]=(mm,dep,face,N,cm);continue
   om,od,of,on,oc=obs[i];common=binary_erosion(mm&om,iterations=2);v=score(om,mm);v['common_visible_interior_px']=int(common.sum());v['full_context_visible_target_IoU']=float((cm&oc).sum()/max(1,(cm|oc).sum()))
   if common.any():
    dz=(1/dep[common]-1/od[common])*1000;an=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N[face[common]],on[of[common]]),-1,1)));v['depth_RMS_mm']=float(np.sqrt(np.mean(dz**2)));v['screen_normal_mean_deg']=float(an.mean())
   else:v.update({'depth_RMS_mm':None,'screen_normal_mean_deg':None})
   vrows.append(v)
  row['held_views']=vrows
  if k!='source':
   tt=row['topology'];io=[v['IoU']for v in vrows];valid=all(v['depth_RMS_mm']is not None for v in vrows);d=float(np.mean([v['depth_RMS_mm']for v in vrows]))if valid else None;cont=float(np.mean([v['contour_px']for v in vrows]));g={'same_valid_closed_budget':tt['T']==580 and tt['V']==292 and tt['boundary']==0 and tt['Euler']==2 and tt['signed_volume_mm3']>0 and not any(tt[z]for z in ['degenerate','bad_winding','nonmanifold']),'strict_self':len(pp)==0,'mean_held_IoU':float(np.mean(io))>=.90,'min_held_IoU':min(io)>=.80,'shape_p95_absolute':row['surface']['mean_direction_p95_mm']<=span*.05,'held_depth_absolute':valid and d<=10,'source_relative_context':len(cc)<=out['actual_arms']['source']['strict_context_pairs'] and not row['novel_offroot_context_ids_vs_source']}
   row['gates']={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'mean_IoU':float(np.mean(io)),'min_IoU':min(io),'mean_held_depth_RMS_mm':d,'mean_contour_px':cont,'mean_screen_normal_deg':float(np.mean([v['screen_normal_mean_deg']for v in vrows]))if valid else None}
  out['actual_arms'][k]=row
 A=out['actual_arms']['A'];B=out['actual_arms']['B'];ag=A['gates'];bg=B['gates'];g={'relative_shape_RMS_gain10pct':B['surface']['bidirectional_RMS_mm']<=.9*A['surface']['bidirectional_RMS_mm'],'held_depth_noninferior_mm':bg['mean_held_depth_RMS_mm']is not None and ag['mean_held_depth_RMS_mm']is not None and bg['mean_held_depth_RMS_mm']<=ag['mean_held_depth_RMS_mm']+1,'held_contour_noninferior_px':bg['mean_contour_px']<=ag['mean_contour_px']+1,'physical_context_nonincrease':B['strict_context_pairs']<=A['strict_context_pairs'] and B['strict_self']<=A['strict_self'] and B['novel_offroot_context_ids_vs_A']==0,'B_absolute_all_pass':bg['all_pass']}
 out['comparison']={'criteria':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'true_relative_bidirectional_RMS_gain':1-B['surface']['bidirectional_RMS_mm']/A['surface']['bidirectional_RMS_mm']};out['seconds']=time.monotonic()-st
 save(Eout/'result-private.json',out);print(A['gates'],B['gates'],out['comparison'],flush=True)
 # Exact original source physical target neutral diagnostic in same common native upstream coordinates, evaluator-only private copy.
 np.savez_compressed(D/'truth-geometry-private.npz',P=P*[-1,1,-1],F=F,UV=np.zeros((len(P),2)))
if __name__=='__main__':main()
