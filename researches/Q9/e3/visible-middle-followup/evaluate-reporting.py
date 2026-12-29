"""Actual exported native A/B source-relative geometry/visible owners and contact gates."""
import sys,argparse,json,hashlib,time,ctypes as C, numpy as np
from pathlib import Path
from scipy.ndimage import binary_erosion,distance_transform_edt
from source_native import POSES,skin_matrices,deform
D=Path(__file__).resolve().parent;S=768;SPAN=.40;VIEWS=[(-30,0),(30,0),(80,0),(0,20)];NAMES=['SiroinoSotai_PC','C_inner','C_armcover']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-15)
def rms(e):return float(np.sqrt(np.mean((e*e).sum(1)))*1000)
def ptr(x):return C.c_void_p(x.ctypes.data)
def basis(yaw,tilt):
 a,b=np.deg2rad([yaw,tilt]);near=np.array([np.sin(b),np.sin(a)*np.cos(b),np.cos(a)*np.cos(b)]);right=unit(np.array([1.,0,0])-near[0]*near);up=np.cross(near,right)
 return np.stack((right,up,near),axis=1)
def render_mask(parts,selected,origin,view,lib):
 pp=[];ff=[];own=[];o=0
 for n,p,f in parts:
  pp.append(p);ff.append(f+o);own.append(selected.astype('i4')if n=='C_armcover' else np.zeros(len(f),'i4'));o+=len(p)
 P=np.vstack(pp);F=np.ascontiguousarray(np.vstack(ff),'i4');owner=np.ascontiguousarray(np.concatenate(own),'i4');B=basis(*view)
 X=(P-origin)@B;X[:,:2]*=S/SPAN;X[:,1]*=-1;X[:,:2]+=S/2;X=np.ascontiguousarray(X,'f8')
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(n)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(X),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(q)for q in ims])
 return ids==1
def mask_measure(a,b):
 if a.sum()<200:return {'qualified':False,'source_pixels':int(a.sum()),'candidate_pixels':int(b.sum())}
 if b.sum()==0:return {'qualified':True,'source_pixels':int(a.sum()),'candidate_pixels':0,'iou':0.,'contour_px':float(S)}
 e=a^binary_erosion(a);f=b^binary_erosion(b);d=distance_transform_edt(~e);q=distance_transform_edt(~f)
 return {'qualified':True,'source_pixels':int(a.sum()),'candidate_pixels':int(b.sum()),'iou':float((a&b).sum()/(a|b).sum()),'contour_px':float((d[f].mean()+q[e].mean())/2)}
def main():
 arg=argparse.ArgumentParser();arg.add_argument('canon',type=Path);arg.add_argument('raster',type=Path);args=arg.parse_args();sys.path.insert(0,str(args.canon/'base/qa'))
 from posed_glb import PosedGLB
 from strict_crossing_gate import exact,cross_exact
 import collections
 a=np.load(D/'private/native-evaluator-source.npz');grid=a['grid'];sel=a['selected'];F=a['C_armcover_F'];rim=np.unique(np.r_[grid[0],grid[-1],grid[:,0],grid[:,-1]])
 unseen=grid[1:-1,1:-1].copy();unseen=np.delete(unseen,7,axis=1).ravel();assert len(unseen)==182 and len(rim)==60
 # Exact actual material-face seam edge ownership (adjacent actual original faces).
 ed=collections.defaultdict(list)
 for j,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):ed[tuple(sorted((int(u),int(v))))].append(j)
 seam=np.array([q for q in ed.values()if len(q)==2 and sel[q[0]]!=sel[q[1]]]);assert len(seam)==60
 src=a['C_armcover_P'];outside=np.setdiff1d(np.arange(len(src)),grid.ravel())
 m={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')};maps={k:np.load(D/'private'/f'{k}-rawmap.npz')for k in m};first={k:{n:np.unique(maps[k][n+'_raw'],return_index=True)[1]for n in NAMES}for k in m}
 read={}
 for k,model in m.items():
  rr={}
  for _,_,nm,p in model.surfaces():
   n=nm.split('/')[0];at=p['attributes'];f=model.triangles(n,p);idx=first[k][n];raw=maps[k][n+'_raw']
   vv=model.array(at['POSITION'])[idx];source=a[n+'_P'];allowed=np.r_[rim,outside]if n=='C_armcover'else np.arange(len(source))
   rr[n]={'I_exact':bool(np.array_equal(raw[f],a[n+'_F'])),'UV_exact':all(np.array_equal(model.array(at[f'TEXCOORD_{j}'])[f].astype('f4'),a[n+'_UV'][:,:,j].astype('f4'))for j in range(a[n+'_UV'].shape[2])),'J_exact':bool(np.array_equal(model.array(at['JOINTS_0'])[idx],a[n+'_J'])),'W_exact':bool(np.array_equal(model.array(at['WEIGHTS_0'])[idx].astype('f4'),a[n+'_W'].astype('f4'))),'protected_P_exact_float32':bool(np.array_equal(vv[allowed].astype('f4'),source[allowed].astype('f4')))}
  read[k]=rr
 lib=C.CDLL(str(args.raster));lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 rig=(a['bones'],a['bind'],a['parent']);jacket={v:a['C_jacket_'+v]for v in ('P','F','J','W')};rows=[];origins={};cpu=time.perf_counter()
 for pose,adj in [('rest',{}),*POSES.items()]:
  pp={}
  for k,model in m.items():
   parts=model.parts(clip=pose if adj else None,time=1 if adj else 0);pts={}
   for p in parts:
    n=p.name.split('/')[0];q=p.points[first[k][n]];assert np.max(np.abs(q[maps[k][n+'_raw']]-p.points))<1e-8;pts[n]=q
   pp[k]=pts
  j=deform(jacket,skin_matrices(rig,adj));origin=pp['source']['C_armcover'].mean(0);origins[pose]=origin.tolist()
  g0=pp['source']['C_armcover'];ref=pp['source'];refn=np.cross(g0[F[:,1]]-g0[F[:,0]],g0[F[:,2]]-g0[F[:,0]]);refa=np.linalg.norm(refn,axis=1)
  def masks(k):return [render_mask([(n,pp[k][n],a[n+'_F'])for n in NAMES]+[('C_jacket',j,jacket['F'])],sel,origin,v,lib)for v in VIEWS]
  srcmask=masks('source');sn=unit(refn);refturn=np.degrees(np.arccos(np.clip((sn[seam[:,0]]*sn[seam[:,1]]).sum(1),-1,1)))
  def physical(g):
   p={'self':exact(g,F,sel)}
   for n in ('SiroinoSotai_PC','C_inner'):
    p[n]=cross_exact(g,F,ref[n],a[n+'_F'],selected_a=sel)
   p['C_jacket']=cross_exact(g,F,j,jacket['F'],selected_a=sel)
   return p
  s0=physical(g0);row={'pose':pose,'source_contacts':{k:len(q)for k,q in s0.items()},'source_qualified_view_count':int(sum(x.sum()>=200 for x in srcmask)),'view_target_m':origin.tolist()}
  for k in ('A','B'):
   assert all(np.array_equal(pp[k][n],ref[n])for n in ('SiroinoSotai_PC','C_inner'));g=pp[k]['C_armcover'];assert np.array_equal(g[rim],g0[rim])and np.array_equal(g[outside],g0[outside])
   error=g-g0;p=physical(g);nn=np.cross(g[F[:,1]]-g[F[:,0]],g[F[:,2]]-g[F[:,0]]);norm=np.linalg.norm(nn,axis=1);u=unit(nn);turn=np.degrees(np.arccos(np.clip((u[seam[:,0]]*u[seam[:,1]]).sum(1),-1,1)));ok=sel&(refa>=1e-12)
   q={'unseen_vertex_RMS_mm':rms(error[unseen]),'unseen_vertex_p95_mm':float(np.percentile(np.linalg.norm(error[unseen],axis=1),95)*1000),'total_patch_RMS_mm':rms(error[grid.ravel()]),'actual_boundary_gap_mm':float(np.max(np.linalg.norm(error[rim],axis=1))*1000),'seam_turn_error_p95_deg':float(np.percentile(np.abs(turn-refturn),95)),'actual_seam_turn_p95_deg':float(np.percentile(turn,95)),'source_seam_turn_p95_deg':float(np.percentile(refturn,95)),'actual_selected_normal_mean_deg':float(np.mean(np.degrees(np.arccos(np.clip((u[ok]*sn[ok]).sum(1),-1,1))))),'min_facet_area_ratio':float(np.min(norm[ok]/refa[ok])),'new_near_zero':int((ok&(norm<1e-12)).sum()),'opposite_facets':int((ok&((refn*nn).sum(1)<0)).sum()),'contacts':{n:len(v)for n,v in p.items()},'new_contact_pairs':{n:len(set(map(tuple,v))-set(map(tuple,s0[n])))for n,v in p.items()},'views':[{'angle':list(v),**mask_measure(x,y)}for v,x,y in zip(VIEWS,srcmask,masks(k))]}
   row[k]=q
  rows.append(row);print(pose,'actual source',row['source_contacts'],'A',row['A']['unseen_vertex_RMS_mm'],row['A']['new_contact_pairs'],'B',row['B']['unseen_vertex_RMS_mm'],row['B']['new_contact_pairs'],flush=True)
 stats={}
 for k in ('A','B'):
  r=[x[k]for x in rows];views=[x for q in r for x in q['views']if x['qualified']]
  ss={'mean_unseen_RMS_mm':float(np.mean([z['unseen_vertex_RMS_mm']for z in r])),'max_unseen_RMS_mm':max(z['unseen_vertex_RMS_mm']for z in r),'max_unseen_p95_mm':max(z['unseen_vertex_p95_mm']for z in r),'mean_iou':float(np.mean([x['iou']for x in views])),'min_iou':min(x['iou']for x in views),'mean_contour_px':float(np.mean([x['contour_px']for x in views])),'min_facet_area_ratio':min(z['min_facet_area_ratio']for z in r),'max_new_near_zero':max(z['new_near_zero']for z in r),'max_opposite_facets':max(z['opposite_facets']for z in r),'seam_turn_error_p95_max_deg':max(z['seam_turn_error_p95_deg']for z in r),'max_new_contact_pairs':{n:max(z['new_contact_pairs'][n]for z in r)for n in r[0]['new_contact_pairs']},'max_boundary_gap_mm':max(z['actual_boundary_gap_mm']for z in r),'qualified_views':len(views)}
  ss['gates_pending_stock']={'G1_native_boundary_readback':all(all(v.values())for v in read[k].values())and ss['max_boundary_gap_mm']==0,'G2_physical':all(all(z[k]['new_contact_pairs'][n]==0 and z[k]['contacts'][n]<=z['source_contacts'][n]for n in z[k]['contacts'])for z in rows),'G3_unseen_geometry':ss['max_unseen_RMS_mm']<=5 and ss['max_unseen_p95_mm']<=10,'G4_held_views':min(z['source_qualified_view_count']for z in rows)>=3 and ss['mean_iou']>=.95 and ss['min_iou']>=.90 and ss['mean_contour_px']<=3,'G5_actual_facets':ss['min_facet_area_ratio']>=.25 and ss['max_new_near_zero']==0 and ss['max_opposite_facets']==0,'G6_physical_seam':ss['max_boundary_gap_mm']==0 and ss['seam_turn_error_p95_max_deg']<=10}
  stats[k]=ss
 A,B=stats['A'],stats['B'];comp={'mean_unseen_RMS_gain':1-B['mean_unseen_RMS_mm']/A['mean_unseen_RMS_mm'],'mean_iou_gain':B['mean_iou']-A['mean_iou'],'mean_contour_gain':1-B['mean_contour_px']/A['mean_contour_px']};comp['gates']={'unseen_geometry':comp['mean_unseen_RMS_gain']>=.20,'held_appearance':comp['mean_iou_gain']>=.01 or comp['mean_contour_gain']>=.15}
 out={'scope':'Actual native source-known sleeve outer chart, strong known-boundary Coons A vs extra observed visible center B, exact native poses and source-relative strict physical IDs, no synthetic geometry or auto correspondence claim','GLB_sha256':{k:sha(D/'private'/f'{k}.glb')for k in m},'readback':read,'states':rows,'summary':stats,'comparative':comp,'native_source_camera_centers':origins,'evaluator_elapsed_s':time.perf_counter()-cpu,'stock_pending':True}
 (D/'evaluation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(stats,indent=2),flush=True)
if __name__=='__main__':main()
