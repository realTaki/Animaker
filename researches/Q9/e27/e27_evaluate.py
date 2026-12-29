"""Frozen true native posed source-relative physical, seam, visibility, and actual band accuracy checks."""
from pathlib import Path
import sys,json,hashlib,time,ctypes as C
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}')
sys.path.insert(0,str(BASE));from native_rig import matrices,deform
from qualify_chart import basis
from e27_roster import HELD,VIEWS,NAMES,CENTER,SPAN,S,STOCK_STATES
from e27_export import expected,export
CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
def ptr(a):return C.c_void_p(a.ctypes.data)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-15)
def project(P,B):
 X=(P-np.array(CENTER))@B;X[:,:2]*=S/SPAN;X[:,1]*=-1;X[:,:2]+=S/2;return X
def raster(a,pp,view,lib):
 P=[];F=[];O=[];off=0
 for i,n in enumerate(NAMES):
  p=pp[n];f=a[n+'_F'];P.append(p);F.append(f+off);O.append(np.full(len(f),i,'i4'));off+=len(p)
 P=np.vstack(P);F=np.ascontiguousarray(np.vstack(F),'i4');owner=np.ascontiguousarray(np.concatenate(O),'i4');B=basis(*view);x=np.ascontiguousarray(project(P,B),'f8');fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],fn)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(fn)@B);L=unit(np.array([-.4,.65,1.]));z=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');fa=ids.copy();im=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(x),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(z),ptr(ids),ptr(fa),*[ptr(q)for q in im]);return ids==0,im[0],ids
def score(A,B):
 n=int(A.sum());m=int(B.sum())
 if n<200:return {'qualified':False,'source_px':n,'candidate_px':m}
 if m==0:return {'qualified':True,'source_px':n,'candidate_px':0,'iou':0.,'contour_px':float(S)}
 x=A^binary_erosion(A);y=B^binary_erosion(B);d=distance_transform_edt(~x);e=distance_transform_edt(~y)
 return {'qualified':True,'source_px':n,'candidate_px':m,'iou':float((A&B).sum()/(A|B).sum()),'contour_px':float((d[y].mean()+e[x].mean())/2)}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fn(p,f):return np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
def main():
 a=np.load(D/'private-eval-context.npz');d=np.load(D/'private-fit-input.npz');em=np.load(D/'private-eval-map.npz');F=d['F'];rim=d['rim'];unseen=np.setdiff1d(np.arange(len(d['P'])),np.r_[rim,d['marker_ix']]);assert len(unseen)==372;seam=em['seam'];profiles={k:expected(a,d,k)for k in ('source','A','B')};models={k:PosedGLB(D/'private'/f'{k}.glb')for k in profiles};maps={k:np.load(D/'private'/f'{k}-rawmap.npz')for k in profiles};idx={k:{n:np.unique(maps[k][n+'_raw'],return_index=True)[1]for n in NAMES}for k in maps}
 rd={};lib=C.CDLL('${ANIMAKE_RASTER_BUILD_ROOT}/raster.so');lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 for k,model in models.items():
  rd[k]={};p=profiles[k]
  for _,_,label,g in model.surfaces():
   n=label.split('/')[0];at=g['attributes'];raw=maps[k][n+'_raw'];i=idx[k][n];f=model.triangles(label,g);J=np.hstack([model.array(at[f'JOINTS_{j}'])[i]for j in range(p[n+'_J'].shape[1]//4)]);W=np.hstack([model.array(at[f'WEIGHTS_{j}'])[i]for j in range(p[n+'_W'].shape[1]//4)])
   rd[k][n]={'P_exact_float32':bool(np.array_equal(model.array(at['POSITION'])[i].astype('f4'),p[n+'_P'].astype('f4'))),'F_exact':bool(np.array_equal(raw[f],p[n+'_F'])),'UV_exact':all(np.array_equal(model.array(at[f'TEXCOORD_{j}'])[f].astype('f4'),p[n+'_UV'][:,:,j].astype('f4'))for j in range(p[n+'_UV'].shape[2])),'J_exact':bool(np.array_equal(J,p[n+'_J'])),'W_exact_float32':bool(np.array_equal(W.astype('f4'),p[n+'_W'].astype('f4')))}
 rows=[];images={};witness={};stock=[];t0=time.perf_counter()
 for pose,ops in ({'rest':{}}|HELD).items():
  M=matrices(a,ops);pp={};errs={};ret={}
  for k,m in models.items():
   pts={};p=profiles[k]
   for x in m.parts(clip=pose if ops else None,time=1 if ops else 0):
    n=x.name.split('/')[0];z=x.points[idx[k][n]];assert np.max(np.abs(z[maps[k][n+'_raw']]-x.points))<1e-8;pts[n]=z
   pp[k]=pts;errs[k]={n:float(np.max(np.linalg.norm(pts[n]-deform(p,n,M),axis=1))*1000)for n in NAMES}
   if ops:
    close={q.name.split('/')[0]:q.points[idx[k][q.name.split('/')[0]]]for q in m.parts(clip=pose,time=2.)};op={q.name.split('/')[0]:q.points[idx[k][q.name.split('/')[0]]]for q in m.parts()};ret[k]={n:float(np.max(np.linalg.norm(close[n]-op[n],axis=1))*1000)for n in NAMES}
   else:ret[k]={n:0. for n in NAMES}
  rp=pp['source'];r=rp['StockingBand'];rN=fn(r,F);rA=np.linalg.norm(rN,axis=1);rr=unit(rN);cn=unit(fn(rp['SockContext'],a['SockContext_F']));turn0=np.degrees(np.arccos(np.clip((rr[seam[:,0]]*cn[seam[:,1]]).sum(1),-1,1)))
  def physical(p):
   out={'self':exact(p,F,np.ones(len(F),bool))}
   for n in NAMES[1:]:
    f=a[n+'_F'];v=rp[n];T=v[f];yes=((T.max(1)>=p.min(0))&(T.min(1)<=p.max(0))).all(1);out[n]=cross_exact(p,F,v,f,selected_b=yes)if yes.any()else np.empty((0,2),'i4')
   return out
  rpairs=physical(r);src=[raster(a,rp,v,lib)for v in VIEWS];row={'pose':pose,'source_counts':{n:len(z)for n,z in rpairs.items()},'source_qualified_views':sum(int(x[0].sum()>=200)for x in src),'native_CPU_mm':errs,'return_mm':ret}
  for k in ('A','B'):
   assert all(np.array_equal(pp[k][n],rp[n])for n in NAMES[1:]);p=pp[k]['StockingBand'];e=p-r;enn=np.linalg.norm(e,axis=1)*1000;n=fn(p,F);ar=np.linalg.norm(n,axis=1);n=unit(n);ok=rA>=1e-12;cn1=np.degrees(np.arccos(np.clip((n[seam[:,0]]*cn[seam[:,1]]).sum(1),-1,1)));pairs=physical(p);counts={}
   for l,z in pairs.items():
    u=set(map(tuple,rpairs[l]));v=set(map(tuple,z));counts[l]={'source':len(u),'total':len(v),'new':len(v-u),'inherited':len(v&u),'resolved':len(u-v)};witness[f'{pose}_{k}_{l}']=np.array(sorted(v-u),'i4').reshape(-1,2)
   im=[raster(a,pp[k],v,lib)for v in VIEWS];views=[{'view':list(v),**score(s[0],q[0])}for v,s,q in zip(VIEWS,src,im)]
   row[k]={'unseen_RMS_mm':float(np.sqrt(np.mean(enn[unseen]**2))),'unseen_p95_mm':float(np.percentile(enn[unseen],95)),'rim_max_mm':float(enn[rim].max()),'rim_p95_mm':float(np.percentile(enn[rim],95)),'rim_errors_mm':enn[rim].tolist(),'seam_turn_p95_deg':float(np.percentile(np.abs(cn1-turn0),95)),'min_area_ratio':float(np.min(ar[ok]/rA[ok])),'opposite_facets':int((ok&((n*rr).sum(1)<0)).sum()),'new_near_zero':int((ok&(ar<1e-12)).sum()),'contacts':counts,'views':views}
   images[f'{pose}_{k}']=np.stack([i[1]for i in im]);images[f'{pose}_{k}_mask']=np.stack([i[0]for i in im])
  images[f'{pose}_source']=np.stack([i[1]for i in src]);images[f'{pose}_source_mask']=np.stack([i[0]for i in src]);rows.append(row)
  print(pose,row['source_counts'],{k:[row[k]['unseen_RMS_mm'],row[k]['rim_max_mm'],{n:v['new']for n,v in row[k]['contacts'].items()}]for k in ('A','B')},flush=True)
  if pose in STOCK_STATES:
   for k in ('source','A','B'):stock.append(export(f'{k}-{pose}-static',profiles[k],None,static_pose=pp[k]))
 f=json.loads((D/'fit-receipt.json').read_text());summary={}
 for k in ('A','B'):
  r=[x[k]for x in rows];v=[x for q in r for x in q['views']if x['qualified']]
  s={'mean_unseen_RMS_mm':float(np.mean([q['unseen_RMS_mm']for q in r])),'max_unseen_RMS_mm':max(q['unseen_RMS_mm']for q in r),'max_unseen_p95_mm':max(q['unseen_p95_mm']for q in r),'max_rim_mm':max(q['rim_max_mm']for q in r),'max_rim_p95_mm':max(q['rim_p95_mm']for q in r),'max_seam_turn_p95_deg':max(q['seam_turn_p95_deg']for q in r),'min_area_ratio':min(q['min_area_ratio']for q in r),'max_opposite':max(q['opposite_facets']for q in r),'max_near_zero':max(q['new_near_zero']for q in r),'mean_iou':float(np.mean([q['iou']for q in v]))if v else None,'min_iou':min((q['iou']for q in v),default=None),'mean_contour_px':float(np.mean([q['contour_px']for q in v]))if v else None,'qualified_views':len(v),'new_pairs':{n:sum(x['contacts'][n]['new']for x in r)for n in r[0]['contacts']},'native_CPU_mm_max':max(max(x['native_CPU_mm'][k].values())for x in rows),'return_mm_max':max(max(x['return_mm'][k].values())for x in rows)}
  s['gates']={'G1':all(all(z.values())for z in rd[k].values()),'G2':all(all(x['new']==0 and x['total']<=x['source']for x in q['contacts'].values())for q in r),'G3':s['max_unseen_RMS_mm']<=.25 and s['max_unseen_p95_mm']<=.50,'G4':bool(v and min(z['source_qualified_views']for z in rows)>=3 and s['mean_iou']>=.98 and s['min_iou']>=.95 and s['mean_contour_px']<=1),'G5':s['min_area_ratio']>=.80 and s['max_opposite']==s['max_near_zero']==0,'G6':s['max_rim_mm']<=.50 and s['max_rim_p95_mm']<=.25 and s['max_seam_turn_p95_deg']<=5,'G7':f[k]['marker_RMS_mm']<=.25,'G8_native_numeric':s['native_CPU_mm_max']<=.01 and s['return_mm_max']<=.005};summary[k]=s
 fresh={}
 for k in ('A','B'):
  r=[x[k]for x in rows if x['pose']!='rest'];v=[x for q in r for x in q['views']if x['qualified']];fresh[k]={'unseen_mean_RMS_mm':float(np.mean([q['unseen_RMS_mm']for q in r])),'pooled_rim_p95_mm':float(np.percentile(np.concatenate([q['rim_errors_mm']for q in r]),95)),'mean_iou':float(np.mean([q['iou']for q in v]))if v else None,'new_pairs':{n:sum(x['contacts'][n]['new']for x in r)for n in r[0]['contacts']}}
 A,B=fresh['A'],fresh['B'];r1=1-B['unseen_mean_RMS_mm']/A['unseen_mean_RMS_mm'] if A['unseen_mean_RMS_mm'] else None;r2=1-B['pooled_rim_p95_mm']/A['pooled_rim_p95_mm']if A['pooled_rim_p95_mm']else None
 cmp={'fresh_summary':fresh,'unseen_gain':r1,'rim_gain':r2,'gates':{'R1':r1>=.25 if r1 is not None else None,'R2':r2>=.20 if r2 is not None else None,'R3':all(B['new_pairs'][n]<=A['new_pairs'][n]for n in A['new_pairs']),'R4':bool(A['mean_iou']is not None and B['mean_iou']is not None and B['mean_iou']>=A['mean_iou']-.01)}}
 out={'native_readback':rd,'native_sha256':{k:sha(D/'private'/f'{k}.glb')for k in models},'known_unseen_V':len(unseen),'seam_edges':len(seam),'states':rows,'summary':summary,'comparative':cmp,'stock_static_receipts':stock,'elapsed_s':time.perf_counter()-t0}
 np.savez_compressed(D/'private/held-render-archive.npz',**images);np.savez_compressed(D/'private/held-new-pairs.npz',**witness);(D/'evaluation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps({'summary':summary,'comparative':cmp},indent=2),flush=True)
if __name__=='__main__':main()
