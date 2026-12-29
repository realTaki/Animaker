"""Independent actual standard GLB readback, shape/pose, native correspondences and rendered owner masks."""
import argparse,ctypes as C,sys,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from geometry import closest_many,frame,boundary,unit
D=Path(__file__).resolve().parent;AXES=['Chest_L','Spine_L'];SHAPES={'neutral':(0,0),'chest-end':(1,0),'spine-end':(0,1),'chest-half':(.5,0),'spine-half':(0,.5),'mixed-35-65':(.35,.65),'mixed-65-35':(.65,.35),'mixed-full':(1,1)};POSES={'rest':None,'bend':'Bend','side':'Side'};YAWS=[0,45,90,155];S=512;ORIGIN=np.array([0,.95,.03]);SPAN=.57
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def rms(x):return float(np.sqrt(np.mean(np.sum(x*x,axis=-1)))*1000)
def mask_metrics(a,b):
 if not a.any() or not b.any():return {'iou':0.,'mean_contour_px':float(S)}
 ea=a^binary_erosion(a);eb=b^binary_erosion(b);da=distance_transform_edt(~ea);db=distance_transform_edt(~eb)
 return {'iou':float((a&b).sum()/(a|b).sum()),'mean_contour_px':float((da[eb].mean()+db[ea].mean())/2)}
def ptr(x):return C.c_void_p(x.ctypes.data)
def mask_render(bp,bf,gp,gf,yaw,lib):
 a=np.deg2rad(yaw);z=np.array([np.sin(a),0,np.cos(a)]);x=np.array([np.cos(a),0,-np.sin(a)]);y=np.cross(z,x);B=np.stack((x,y,z),axis=1)
 P=np.vstack((bp,gp));F=np.vstack((bf,gf+len(bp))).astype('i4');owner=np.r_[np.zeros(len(bf),'i4'),np.ones(len(gf),'i4')]
 PP=(P-ORIGIN)@B;PP[:,:2]*=S/SPAN;PP[:,1]*=-1;PP[:,:2]+=S/2;PP=np.ascontiguousarray(PP,'f8')
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(n)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(PP),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(q)for q in ims])
 return ids==1
def main():
 ar=argparse.ArgumentParser();ar.add_argument('canonical',type=Path);ar.add_argument('raster',type=Path);args=ar.parse_args()
 sys.path.insert(0,str(args.canonical/'base/qa'))
 from posed_glb import PosedGLB
 from strict_crossing_gate import exact,cross_exact
 lib=C.CDLL(str(args.raster));lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 a=np.load(D/'private/fit-input.npz');models={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')};maps={k:np.load(D/'private'/f'{k}-raw-map.npz')for k in models}
 rawfirst={};read={}
 for k,m in models.items():
  rawfirst[k]={};checks={};parts=list(m.parts())
  for p in ('body','garment'):
   _,first=np.unique(maps[k][p+'_raw'],return_index=True);rawfirst[k][p]=first
   prim=next(q for _,_,nm,q in m.surfaces()if nm==p+'/0');at=prim['attributes'];F=m.triangles(p,prim);assert np.array_equal(maps[k][p+'_raw'][F],a[p+'_F'])
   res={'native_T':len(F),'native_render_V':len(maps[k][p+'_raw']),'native_raw_V':len(first),'I_raw_exact':True,'UV_exact':True,'J_exact':True,'W_exact':True}
   for j in range(a[p+'_UV'].shape[2]):res['UV_exact'] &= np.array_equal(m.array(at[f'TEXCOORD_{j}'])[F].astype('f4'),a[p+'_UV'][:,:,j].astype('f4'))
   res['J_exact']=bool(np.array_equal(m.array(at['JOINTS_0'])[first],a[p+'_J']))
   res['W_exact']=bool(np.array_equal(m.array(at['WEIGHTS_0'])[first].astype('f4'),a[p+'_W'].astype('f4')))
   res['raw_P_neutral_error_mm']=float(np.max(np.linalg.norm(next(s.points for s in parts if s.name==p+'/0')[first]-a[p+'_P'],axis=1))*1000)
   res['morph_names_exact']=m.morph_names(next(n for n,_,nm,_ in m.surfaces()if nm==p+'/0'))==AXES
   checks[p]=res
  target=m.parts(morphs=dict(zip(AXES,[.65,.35])));clip=m.parts(clip='ShapePreview',time=2);ret=m.parts(clip='ShapePreview',time=4)
  checks['shapePreview_frame2_error_mm']=max(float(np.max(np.linalg.norm(t.points-c.points,axis=1))*1000)for t,c in zip(target,clip))
  checks['shapePreview_return_mm']=max(float(np.max(np.linalg.norm(t.points-c.points,axis=1))*1000)for t,c in zip(parts,ret))
  checks['joint_pose_moved_mm']=max(float(np.max(np.linalg.norm(t.points[rawfirst[k]['garment']]-parts[1].points[rawfirst[k]['garment']],axis=1))*1000)for t in m.parts(clip='Bend',time=1) if t.name=='garment/0')
  read[k]=checks
 F,G=a['body_F'],a['garment_F'];fixed,_=boundary(G);rows=[];worst={};cpu=time.perf_counter()
 for sn,v in SHAPES.items():
  for pk,clip in POSES.items():
   pp={}
   for k,m in models.items():
    ps=m.parts(morphs=dict(zip(AXES,v)),clip=clip,time=1 if clip else 0)
    ps={p.name.split('/')[0]:p.points for p in ps};xyz={}
    for p in ('body','garment'):
     q=ps[p][rawfirst[k][p]];rr=maps[k][p+'_raw'];assert np.max(np.abs(q[rr]-ps[p]))<1e-8
     xyz[p]=q
    pp[k]=xyz
   bp=pp['source']['body'];base=pp['source']['garment'];smask=[mask_render(bp,F,base,G,yaw,lib)for yaw in YAWS]
   assert all(s.any()for s in smask)
   rn=np.cross(base[G[:,1]]-base[G[:,0]],base[G[:,2]]-base[G[:,0]]);rnrm=np.linalg.norm(rn,axis=1)
   def measure(gp):
    cp=cross_exact(gp,G,bp,F);sp=exact(gp,G,np.ones(len(G),bool))
    j,b,q,d=closest_many(bp,F,gp);sg=((gp-q)*frame(bp[F[j]])[:,:,2]).sum(1)
    return cp,sp,sg
   cp,sp,sg=measure(base);sr={'cross':len(cp),'self':len(sp),'gap_p05_mm':float(np.percentile(sg,5)*1000),'gap_min_mm':float(sg.min()*1000),'negative_gap_vertices':int((sg<0).sum())}
   row={'shape':sn,'weights':list(v),'pose':pk,'held':sn not in ('neutral','chest-end','spine-end'),'source':sr}
   for key in ('A','B'):
    assert np.array_equal(pp[key]['body'],bp)
    gp=pp[key]['garment'];p,s,gg=measure(gp);err=gp-base;nn=np.cross(gp[G[:,1]]-gp[G[:,0]],gp[G[:,2]]-gp[G[:,0]]);ln=np.linalg.norm(nn,axis=1)
    q={tuple(x)for x in cp};qself={tuple(x)for x in sp};ir=((rn*nn).sum(1)<0)&(rnrm>1e-12)
    masks=[mask_metrics(ref,mask_render(bp,F,gp,G,yaw,lib)) for yaw,ref in zip(YAWS,smask)]
    row[key]={'rms_mm':rms(err),'p95_mm':float(np.percentile(np.linalg.norm(err,axis=1),95)*1000),'boundary_rms_mm':rms(err[fixed]),'boundary_max_mm':float(np.linalg.norm(err[fixed],axis=1).max()*1000),'cross':len(p),'new_cross_pairs':len({tuple(x)for x in p}-q),'self':len(s),'new_self_pairs':len({tuple(x)for x in s}-qself),'gap_p05_mm':float(np.percentile(gg,5)*1000),'gap_min_mm':float(gg.min()*1000),'negative_gap_vertices':int((gg<0).sum()),'gap_p05_loss_mm':float((np.percentile(sg,5)-np.percentile(gg,5))*1000),'opposite_facets':int(ir.sum()),'new_near_zero_facets':int(((ln<1e-12)&(rnrm>=1e-12)).sum()),'min_facet_area_ratio':float((ln[rnrm>=1e-12]/rnrm[rnrm>=1e-12]).min()),'views':[{'yaw':yaw,**ma}for yaw,ma in zip(YAWS,masks)]}
   rows.append(row);print(sn,pk,'source',sr['cross'],sr['self'],'A',row['A']['cross'],row['A']['rms_mm'],'B',row['B']['cross'],row['B']['rms_mm'],flush=True)
 fit=json.loads((D/'fit-receipt.json').read_text());S1={}
 for k in ('A','B'):
  h=[r[k]for r in rows if r['held']];allr=[r[k]for r in rows];vh=[q for r in h for q in r['views']]
  ss={'held_mean_rms_mm':float(np.mean([r['rms_mm']for r in h])),'held_max_rms_mm':max(r['rms_mm']for r in h),'held_max_p95_mm':max(r['p95_mm']for r in h),'held_max_boundary_rms_mm':max(r['boundary_rms_mm']for r in h),'held_max_boundary_error_mm':max(r['boundary_max_mm']for r in h),'held_max_p05_gap_loss_mm':max(r['gap_p05_loss_mm']for r in h),'held_mean_iou':float(np.mean([x['iou']for x in vh])),'held_min_iou':min(x['iou']for x in vh),'held_mean_contour_px':float(np.mean([x['mean_contour_px']for x in vh])),'held_min_facet_area_ratio':min(r['min_facet_area_ratio']for r in h),'max_opposite_facets':max(r['opposite_facets']for r in h),'max_new_self':max(r['new_self_pairs']for r in allr),'max_new_cross':max(r['new_cross_pairs']for r in allr),'max_total_cross':max(r['cross']for r in allr),'max_total_self':max(r['self']for r in allr)}
  r=read[k];ss['gates_without_stock']={'G1_readback':all(r[p]['I_raw_exact']and r[p]['UV_exact']and r[p]['J_exact']and r[p]['W_exact']and r[p]['raw_P_neutral_error_mm']<=.002 and r[p]['morph_names_exact'] for p in ('body','garment')),'G2_physical':all(r[k]['self']<=r['source']['self'] and r[k]['cross']<=r['source']['cross'] and r[k]['new_self_pairs']==0 and r[k]['new_cross_pairs']==0 for r in rows),'G3_geometry':ss['held_max_rms_mm']<=2 and ss['held_max_p95_mm']<=4,'G4_boundary_gap':ss['held_max_boundary_rms_mm']<=2 and ss['held_max_boundary_error_mm']<=4 and ss['held_max_p05_gap_loss_mm']<=1,'G5_view':ss['held_mean_iou']>=.98 and ss['held_min_iou']>=.95 and ss['held_mean_contour_px']<=1.5,'G6_facets':ss['held_min_facet_area_ratio']>=.25 and ss['max_opposite_facets']==0 and all(x['new_near_zero_facets']==0 for x in h),'G7_morph_pose_pending_stock':r['shapePreview_frame2_error_mm']<=.002 and r['shapePreview_return_mm']<=.002 and r['joint_pose_moved_mm']>1}
  S1[k]=ss
 comp={'time_ratio':fit['B_total_elapsed_s']/fit['A_total_elapsed_s'],'mean_rms_B_minus_A_mm':S1['B']['held_mean_rms_mm']-S1['A']['held_mean_rms_mm'],'mean_iou_B_minus_A':S1['B']['held_mean_iou']-S1['A']['held_mean_iou']};comp['gates']={'time':comp['time_ratio']<=.5,'rms':comp['mean_rms_B_minus_A_mm']<=.5,'IoU':comp['mean_iou_B_minus_A']>=-.01}
 result={'source':{'neutral_rest_cross':rows[0]['source']['cross'],'max_source_cross':max(r['source']['cross']for r in rows),'max_source_self':max(r['source']['self']for r in rows)},'scope':'24 actual native shape/pose states; 15 held, four views each, source author garment morphs only evaluator; ordinary native body pose diagnostic, not mocap','source_GLB_SHA256':sha(D/'private/source.glb'),'A_GLB_SHA256':sha(D/'private/A.glb'),'B_GLB_SHA256':sha(D/'private/B.glb'),'readback':read,'states':rows,'summary':S1,'comparative':comp,'eval_elapsed_s':time.perf_counter()-cpu,'stock_pending':True}
 dump(D/'evaluation.json',result);print(json.dumps(S1,indent=2),flush=True)
if __name__=='__main__':main()
