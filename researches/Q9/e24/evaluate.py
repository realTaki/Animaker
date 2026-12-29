"""Frozen actual source-relative held native GLB and physical silhouette evaluation. No fit."""
import time,json,hashlib,sys,ctypes as C,collections
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from native_rig import HELD,matrices,deform
from export_native import NAMES,sha,unit,export
from qualify_chart import basis,project,CENTER,SPAN,S
D=Path(__file__).resolve().parent
CANON=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
VIEWS=[(y,0)for y in (15,75,135,195,255,315)]+[(45,15),(225,-15)]
def ptr(a):return C.c_void_p(a.ctypes.data)
def raster(a,positions,view,lib):
 P=[];F=[];owner=[];offset=0
 for i,n in enumerate(NAMES):
  p=positions[n];f=a[n+'_F'];P.append(p);F.append(f+offset);owner.append(np.full(len(f),i,'i4'));offset+=len(p)
 P=np.vstack(P);F=np.ascontiguousarray(np.vstack(F),'i4');owner=np.ascontiguousarray(np.concatenate(owner),'i4');B=basis(*view)
 v=np.ascontiguousarray(project(P,B),'f8');n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(n)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);o=np.full((S,S),-1,'i4');face=o.copy();im=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(v),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(o),ptr(face),*[ptr(q)for q in im]);return o==0,im[0],o
def score(a,b):
 n=int(a.sum());m=int(b.sum())
 if n<200:return {'qualified':False,'source_px':n,'candidate_px':m}
 if m==0:return {'qualified':True,'source_px':n,'candidate_px':0,'iou':0.,'contour_px':float(S)}
 x=a^binary_erosion(a);y=b^binary_erosion(b);d=distance_transform_edt(~x);e=distance_transform_edt(~y)
 return {'qualified':True,'source_px':n,'candidate_px':m,'iou':float((a&b).sum()/(a|b).sum()),'contour_px':float((d[y].mean()+e[x].mean())/2)}
def rms(p):return float(np.sqrt(np.mean(np.sum(p*p,axis=1)))*1000)
def main():
 sys.path.insert(0,str(CANON/'base/qa'))
 from posed_glb import PosedGLB
 from strict_crossing_gate import exact,cross_exact
 a=np.load(D/'private-native-source.npz');d=np.load(D/'private-chart-fit-input.npz');F=a['Skirt_F'];P=a['Skirt_P'];rim=np.unique(np.r_[d['topI'],d['hemI']]);unseen=np.setdiff1d(np.arange(len(P)),np.r_[rim,d['marks']]);E=collections.defaultdict(list)
 for j,f in enumerate(F):
  for i,k in zip(f,np.roll(f,-1)):E[tuple(sorted((int(i),int(k))))].append(j)
 nearV=np.unique([i for e in E if any(j in rim for j in e)for i in e]);seam=np.array([v for e,v in E.items()if len(v)==2 and any(i in rim for i in e) and not all(i in rim for i in e)])
 assert len(seam)>0
 model={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')};maps={k:np.load(D/'private'/f'{k}-rawmap.npz')for k in model};first={k:{n:np.unique(maps[k][n+'_raw'],return_index=True)[1]for n in NAMES}for k in maps}
 original={k:{n:a[n+'_P']if k=='source'or n!='Skirt'else np.load(D/f'private-{k}.npz')['P']for n in NAMES}for k in model};rd={}
 for k,m in model.items():
  rd[k]={}
  for _,_,name,p in m.surfaces():
   n=name.split('/')[0];at=p['attributes'];ix=m.triangles(name,p);i0=first[k][n];raw=maps[k][n+'_raw'];J=np.hstack([m.array(at[f'JOINTS_{j}'])[i0]for j in range(a[n+'_J'].shape[1]//4)]);W=np.hstack([m.array(at[f'WEIGHTS_{j}'])[i0]for j in range(a[n+'_W'].shape[1]//4)]);P0=m.array(at['POSITION'])[i0];protect=rim if n=='Skirt'else np.arange(len(P0))
   rd[k][n]={'I_exact':bool(np.array_equal(raw[ix],a[n+'_F'])),'UV_exact':all(np.array_equal(m.array(at[f'TEXCOORD_{i}'])[ix].astype('f4'),a[n+'_UV'][:,:,i].astype('f4'))for i in range(a[n+'_UV'].shape[2])),'J_exact':bool(np.array_equal(J,a[n+'_J'])),'W_exact':bool(np.array_equal(W.astype('f4'),a[n+'_W'].astype('f4'))),'protected_P_exact':bool(np.array_equal(P0[protect].astype('f4'),a[n+'_P'][protect].astype('f4'))),'expected_candidate_P_exact':bool(np.array_equal(P0.astype('f4'),original[k][n].astype('f4')))}
 lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 rec=[];witness={};t0=time.perf_counter();images={};stock=[]
 for pose,ops in ({'rest':{}}|HELD).items():
  M=matrices(a,ops);pp={};errors={};returns={}
  for k,m in model.items():
   parts=m.parts(clip=None if not ops else pose,time=0 if not ops else 1.);pts={}
   for q in parts:
    n=q.name.split('/')[0];p=q.points[first[k][n]];assert np.max(np.abs(p[maps[k][n+'_raw']]-q.points))<1e-8;pts[n]=p
   pp[k]=pts;errors[k]={n:float(np.linalg.norm(pts[n]-deform(a,n,M,original[k][n]),axis=1).max()*1000)for n in NAMES}
   if ops:
    ends={q.name.split('/')[0]:q.points[first[k][q.name.split('/')[0]]]for q in m.parts(clip=pose,time=2.)}
    # End exactly clip start (actual evaluator samples endpoint, no runtime loop wrapping assertion).
    opens={q.name.split('/')[0]:q.points[first[k][q.name.split('/')[0]]]for q in m.parts()}
    returns[k]={n:float(np.linalg.norm(ends[n]-opens[n],axis=1).max()*1000)for n in NAMES}
   else:returns[k]={n:0. for n in NAMES}
  ref=pp['source'];refP=ref['Skirt'];rN=np.cross(refP[F[:,1]]-refP[F[:,0]],refP[F[:,2]]-refP[F[:,0]]);rA=np.linalg.norm(rN,axis=1);rN=unit(rN);turn0=np.degrees(np.arccos(np.clip((rN[seam[:,0]]*rN[seam[:,1]]).sum(1),-1.,1.)))
  def physical(q):
   p=q['Skirt'];out={'self':exact(p,F,np.ones(len(F),bool))}
   for n in NAMES[1:]:
    f=a[n+'_F'];v=ref[n];T=v[f];sel=((T.max(1)>=p.min(0))&(T.min(1)<=p.max(0))).all(1);out[n]=cross_exact(p,F,v,f,selected_b=sel)if sel.any()else np.zeros((0,2),'i4')
   return out
  rp=physical(ref);src=[raster(a,ref,v,lib)for v in VIEWS];row={'pose':pose,'source_count':{n:len(q)for n,q in rp.items()},'source_qualified_views':int(sum(x[0].sum()>=200 for x in src)),'native_CPU_mm':errors,'return_mm':returns}
  for k in ('A','B'):
   p=pp[k]['Skirt'];assert all(np.array_equal(pp[k][n],ref[n])for n in NAMES[1:]);x=physical(pp[k]);N=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]);area=np.linalg.norm(N,axis=1);normal=unit(N);turn=np.degrees(np.arccos(np.clip((normal[seam[:,0]]*normal[seam[:,1]]).sum(1),-1,1)));ok=rA>=1e-12;contacts={}
   for n,q in x.items():
    before=set(map(tuple,rp[n]));after=set(map(tuple,q));contacts[n]={'total':len(after),'source':len(before),'new':len(after-before),'inherited':len(after&before),'resolved':len(before-after)};witness[f'{pose}_{k}_{n}']=np.asarray(sorted(after-before),'i4').reshape(-1,2)
   im=[raster(a,pp[k],v,lib)for v in VIEWS];vrow=[{'view':list(v),**score(s[0],b[0])}for v,s,b in zip(VIEWS,src,im)];e=p-refP
   row[k]={'unseen_RMS_mm':rms(e[unseen]),'unseen_p95_mm':float(np.percentile(np.linalg.norm(e[unseen],axis=1),95)*1000),'rim_max_mm':float(np.linalg.norm(e[rim],axis=1).max()*1000),'min_area_ratio':float(np.min(area[ok]/rA[ok])),'new_near_zero':int((ok&(area<1e-12)).sum()),'opposite_facets':int((ok&((rN*normal).sum(1)<0)).sum()),'first_band_turn_delta_p95_deg':float(np.percentile(np.abs(turn-turn0),95)),'normal_mean_delta_deg':float(np.degrees(np.arccos(np.clip((rN[ok]*normal[ok]).sum(1),-1,1))).mean()),'contacts':contacts,'views':vrow}
   images[f'{pose}_{k}']=np.stack([i[1]for i in im]);images[f'{pose}_{k}_mask']=np.stack([i[0]for i in im])
  images[f'{pose}_source']=np.stack([i[1]for i in src]);images[f'{pose}_source_mask']=np.stack([i[0]for i in src]);rec.append(row)
  print(pose,row['source_count'],{k:[row[k]['unseen_RMS_mm'],{n:v['new']for n,v in row[k]['contacts'].items()}]for k in ('A','B')},flush=True)
  if pose in ('rest','left_forward40','mixed_walk'):
   for k in ('source','A','B'):stock.append(export(f'{k}-{pose}-static',a,None,static_pose=pp[k]))
 fit=json.loads((D/'fit-receipt.json').read_text());sums={}
 for k in ('A','B'):
  allv=[q for r in rec for q in r[k]['views']if q['qualified']];r=[q[k]for q in rec]
  counts={n:sum(q['contacts'][n]['new']for q in r)for n in r[0]['contacts']}
  s={'mean_unseen_RMS_mm':float(np.mean([q['unseen_RMS_mm']for q in r])),'max_unseen_RMS_mm':max(q['unseen_RMS_mm']for q in r),'max_unseen_p95_mm':max(q['unseen_p95_mm']for q in r),'mean_iou':float(np.mean([q['iou']for q in allv])),'min_iou':min(q['iou']for q in allv),'mean_contour_px':float(np.mean([q['contour_px']for q in allv])),'min_area_ratio':min(q['min_area_ratio']for q in r),'max_near_zero':max(q['new_near_zero']for q in r),'max_opposite':max(q['opposite_facets']for q in r),'max_first_band_turn_delta_p95_deg':max(q['first_band_turn_delta_p95_deg']for q in r),'new_pair_occurrence':counts,'max_rim_mm':max(q['rim_max_mm']for q in r),'native_CPU_mm_max':max(max(q['native_CPU_mm'][k].values())for q in rec),'return_mm_max':max(max(q['return_mm'][k].values())for q in rec),'qual_views':len(allv)}
  s['gates']={'G1':all(all(q.values())for q in rd[k].values())and s['max_rim_mm']<=.005,'G2':all(all(v['new']==0 and v['total']<=v['source']for v in q['contacts'].values())for q in r),'G3':s['max_unseen_RMS_mm']<=5 and s['max_unseen_p95_mm']<=10,'G4':len(allv)>0 and s['mean_iou']>=.95 and s['min_iou']>=.90 and s['mean_contour_px']<=3,'G5':s['min_area_ratio']>=.25 and s['max_near_zero']==s['max_opposite']==0,'G6':s['max_first_band_turn_delta_p95_deg']<=10,'G7':fit[k]['marker_RMS_mm']<=3 and (k=='A'or fit[k]['marker_RMS_mm']<=fit['A']['marker_RMS_mm']+.75),'G8_native_numeric':s['native_CPU_mm_max']<=.01 and s['return_mm_max']<=.005}
  sums[k]=s
 A,B=sums['A'],sums['B'];an=sum(A['new_pair_occurrence'][n]for n in ('SiroinoSotai_PC','Panties','Socks'));bn=sum(B['new_pair_occurrence'][n]for n in ('SiroinoSotai_PC','Panties','Socks'));cmp={'A_target_new':an,'B_target_new':bn,'reduction':1-bn/an if an>0 else None,'gates':{'novel_target_contact_gain':bn<=.5*an if an>0 else None,'not_worse_other_contacts':all(B['new_pair_occurrence'][n]<=A['new_pair_occurrence'][n]for n in ('self','Cloth')),'held_shape':B['mean_unseen_RMS_mm']<=A['mean_unseen_RMS_mm']+1 and B['mean_iou']>=A['mean_iou']-.01}}
 out={'candidate_sha256':{k:sha(D/'private'/f'{k}.glb')for k in model},'native_readback':rd,'actual_unseen_count':len(unseen),'actual_rim_count':len(rim),'actual_first_band_edge_count':len(seam),'states':rec,'summary':sums,'comparative':cmp,'static_stock_receipts':stock,'elapsed_s':time.perf_counter()-t0}
 np.savez_compressed(D/'private/held-render-archive.npz',**images);np.savez_compressed(D/'private/held-new-pairs.npz',**witness);(D/'evaluation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'summary':sums,'compare':cmp},indent=2),flush=True)
if __name__=='__main__':main()
