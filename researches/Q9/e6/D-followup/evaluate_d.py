"""D diagnostic exact native evaluation, no qualification reversal; reuse original geometry/mask primitives."""
import argparse,ctypes as C,sys,json,time,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;ROOT=D.parent;sys.path.insert(0,str(ROOT))
from evaluate import AXES,SHAPES,POSES,YAWS,S,ptr,mask_render,mask_metrics,sha,rms
from geometry import closest_many,frame,boundary
C_FRESH={'new-20-80':(.2,.8),'new-80-20':(.8,.2),'new-80-80':(.8,.8)}
FRESH={'D-15-45':(.15,.45),'D-55-90':(.55,.9),'D-90-25':(.9,.25)}
from gap_control import axis_for,PAIR
def main():
 ap=argparse.ArgumentParser();ap.add_argument('canonical',type=Path);ap.add_argument('raster',type=Path);args=ap.parse_args();sys.path.insert(0,str(args.canonical/'base/qa'))
 from posed_glb import PosedGLB
 from strict_crossing_gate import exact,cross_exact
 lib=C.CDLL(str(args.raster));lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
 a=np.load(ROOT/'private/fit-input.npz');files={'source':ROOT/'private/source.glb','C':ROOT/'C-followup/private/C.glb','D':D/'private/D.glb'}
 models={k:PosedGLB(p)for k,p in files.items()};maps={k:np.load(p.parent/f'{k}-raw-map.npz')for k,p in files.items()};first={}
 for k in models:first[k]={p:np.unique(maps[k][p+'_raw'],return_index=True)[1]for p in ('body','garment')}
 # C verifies unchanged neutral topology/source UV/J/W and actual native control.
 read={}
 for k,m in models.items():
  chk={};parts={q.name.split('/')[0]:q for q in m.parts()}
  for p in ('body','garment'):
   _,_,_,pr=next(v for v in m.surfaces()if v[2]==p+'/0');at=pr['attributes'];F=m.triangles(p,pr);ids=first[k][p]
   UV=all(np.array_equal(m.array(at[f'TEXCOORD_{j}'])[F].astype('f4'),a[p+'_UV'][:,:,j].astype('f4'))for j in range(a[p+'_UV'].shape[2]))
   I=np.array_equal(maps[k][p+'_raw'][F],a[p+'_F'])
   J=np.array_equal(m.array(at['JOINTS_0'])[ids],a[p+'_J']);W=np.array_equal(m.array(at['WEIGHTS_0'])[ids].astype('f4'),a[p+'_W'].astype('f4'))
   err=float(np.max(np.linalg.norm(parts[p].points[ids]-a[p+'_P'],axis=1))*1000)
   chk[p]={'I_exact':bool(I),'UV_exact':bool(UV),'J_exact':bool(J),'W_exact':bool(W),'P_neutral_error_mm':err}
  target=m.parts(morphs=dict(zip(AXES,[.65,.35])));clip=m.parts(clip='ShapePreview',time=2);ret=m.parts(clip='ShapePreview',time=4)
  chk['shapePreview_error_mm']=max(float(np.max(np.linalg.norm(t.points-c.points,axis=1))*1000)for t,c in zip(target,clip))
  chk['return_error_mm']=max(float(np.max(np.linalg.norm(parts[t.name.split('/')[0]].points-t.points,axis=1))*1000)for t in ret)
  chk['bend_moved_mm']=max(float(np.max(np.linalg.norm(parts[t.name.split('/')[0]].points-t.points,axis=1))*1000)for t in m.parts(clip='Bend',time=1)if t.name=='garment/0')
  read[k]=chk
 bf,gf=a['body_F'],a['garment_F'];rim,_=boundary(gf);rows=[];cpu=time.perf_counter()
 # Genuine 24 previously observed regression states plus 9 newly declared held states.
 for sn,v in (SHAPES|C_FRESH|FRESH).items():
  fresh=sn in FRESH
  pose_list=[('rest',None,0.),('bend75','Bend',.75),('side25','Side',.25),('side75','Side',.75)] if fresh else [(pn,clip,.5 if sn in C_FRESH else 1.) for pn,clip in POSES.items()]
  for pn,clip,moment in pose_list:
   pp={}
   for k,m in models.items():
    ps=m.parts(morphs=dict(zip(AXES,v)),clip=clip,time=moment if clip else 0);xyz={}
    for q in ps:
     nm=q.name.split('/')[0];xx=q.points[first[k][nm]];assert np.max(np.abs(xx[maps[k][nm+'_raw']]-q.points))<1e-8;xyz[nm]=xx
    pp[k]=xyz
   bp=pp['source']['body'];g0=pp['source']['garment'];rn=np.cross(g0[gf[:,1]]-g0[gf[:,0]],g0[gf[:,2]]-g0[gf[:,0]]);norm=np.linalg.norm(rn,axis=1)
   sm=[mask_render(bp,bf,g0,gf,yaw,lib)for yaw in YAWS];assert all(x.any()for x in sm)
   def measure(g):
    p=cross_exact(g,gf,bp,bf);s=exact(g,gf,np.ones(len(gf),bool));j,b,q,di=closest_many(bp,bf,g);sg=((g-q)*frame(bp[bf[j]])[:,:,2]).sum(1)
    return p,s,sg
   p0,s0,sg0=measure(g0);row={'shape':sn,'weights':list(v),'pose':pn,'pose_time':moment if clip else 0,'fresh_held':fresh,'historical_regression':not fresh,'prior_held_shape':sn not in ('neutral','chest-end','spine-end') and not fresh,'source':{'cross':len(p0),'self':len(s0),'gap_p05_mm':float(np.percentile(sg0,5)*1000),'gap_min_mm':float(sg0.min()*1000),'target_pair':tuple(PAIR) in set(map(tuple,s0)),'alternate_pair':(251,298) in set(map(tuple,s0))}}
   for k in ('C','D'):
    assert np.array_equal(pp[k]['body'],bp)
    g=pp[k]['garment'];p,s,sg=measure(g);e=g-g0;n=np.cross(g[gf[:,1]]-g[gf[:,0]],g[gf[:,2]]-g[gf[:,0]]);ln=np.linalg.norm(n,axis=1);ok=norm>=1e-12
    view=[mask_metrics(x,mask_render(bp,bf,g,gf,yaw,lib))for x,yaw in zip(sm,YAWS)]
    TA,TB=g[gf[list(PAIR)]]*1000;nn,_=axis_for(TA,TB);targetgap=float((TB@nn).min()-(TA@nn).max());row[k]={'target_pair':tuple(PAIR)in set(map(tuple,s)),'target_dynamic_gap_mm':targetgap,'alternate_pair':(251,298)in set(map(tuple,s)),'rms_mm':rms(e),'p95_mm':float(np.percentile(np.linalg.norm(e,axis=1),95)*1000),'boundary_rms_mm':rms(e[rim]),'boundary_max_mm':float(np.linalg.norm(e[rim],axis=1).max()*1000),'cross':len(p),'self':len(s),'new_cross_pairs':len(set(map(tuple,p))-set(map(tuple,p0))),'new_self_pairs':len(set(map(tuple,s))-set(map(tuple,s0))),'gap_p05_mm':float(np.percentile(sg,5)*1000),'gap_p05_loss_mm':float((np.percentile(sg0,5)-np.percentile(sg,5))*1000),'opposite_facets':int((((rn*n).sum(1)<0)&ok).sum()),'new_near_zero_facets':int(((ln<1e-12)&ok).sum()),'min_facet_area_ratio':float((ln[ok]/norm[ok]).min()),'worst_facet_ID':int(np.flatnonzero(ok)[np.argmin(ln[ok]/norm[ok])]),'views':[{'yaw':y,**x}for x,y in zip(view,YAWS)]}
   rows.append(row);print(sn,pn,'C',row['C']['new_self_pairs'],row['C']['min_facet_area_ratio'],'D',row['D']['new_self_pairs'],row['D']['min_facet_area_ratio'],flush=True)
 summary={}
 for scope in ('historical_regression','fresh_held'):
  group=[r for r in rows if r[scope]];summary[scope]={}
  for k in ('C','D'):
   z=[r[k]for r in group];v=[v for x in z for v in x['views']]
   rr={'mean_rms_mm':float(np.mean([x['rms_mm']for x in z])),'max_rms_mm':max(x['rms_mm']for x in z),'max_p95_mm':max(x['p95_mm']for x in z),'max_boundary_rms_mm':max(x['boundary_rms_mm']for x in z),'max_boundary_max_mm':max(x['boundary_max_mm']for x in z),'max_gap_p05_loss_mm':max(x['gap_p05_loss_mm']for x in z),'mean_iou':float(np.mean([x['iou']for x in v])),'min_iou':min(x['iou']for x in v),'mean_contour_px':float(np.mean([x['mean_contour_px']for x in v])),'max_new_cross':max(x['new_cross_pairs']for x in z),'max_cross':max(x['cross']for x in z),'max_new_self':max(x['new_self_pairs']for x in z),'max_self':max(x['self']for x in z),'min_area_ratio':min(x['min_facet_area_ratio']for x in z),'max_opposite':max(x['opposite_facets']for x in z),'max_new_near_zero':max(x['new_near_zero_facets']for x in z)}
   q=read[k];rr['gates_without_stock']={'G1_readback':all(q[p]['I_exact']and q[p]['UV_exact']and q[p]['J_exact']and q[p]['W_exact']and q[p]['P_neutral_error_mm']<=.002 for p in ('body','garment')),'G2_physical':all(r[k]['self']<=r['source']['self'] and r[k]['cross']<=r['source']['cross'] and r[k]['new_self_pairs']==0 and r[k]['new_cross_pairs']==0 for r in group),'G3_geometry':rr['max_rms_mm']<=2 and rr['max_p95_mm']<=4,'G4_boundary_gap':rr['max_boundary_rms_mm']<=2 and rr['max_boundary_max_mm']<=4 and rr['max_gap_p05_loss_mm']<=1,'G5_view':rr['mean_iou']>=.98 and rr['min_iou']>=.95 and rr['mean_contour_px']<=1.5,'G6_facets':rr['min_area_ratio']>=.25 and rr['max_opposite']==0 and rr['max_new_near_zero']==0,'G7_morph_pose_pending_stock':q['shapePreview_error_mm']<=.002 and q['return_error_mm']<=.002 and q['bend_moved_mm']>1}
   summary[scope][k]=rr
 result={'scope':'Diagnostic only despite original guard FAIL. Actual same native source plus frozen C vs exact original .030mm D. All 33 historical states development regression; 12 new held shape/pose states, original same four views and unchanged actual source-relative gates; source authored key evaluator only','native_glbs':{k:sha(p)for k,p in files.items()},'readback':read,'states':rows,'summary':summary,'eval_elapsed_s':time.perf_counter()-cpu,'stock_pending':True}
 (D/'evaluation-d.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
