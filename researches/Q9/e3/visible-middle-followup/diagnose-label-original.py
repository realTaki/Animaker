"""Post-score original actual fold/visibility witness localization, no fit changes."""
import sys,json,ctypes as C,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
from evaluate import S,SPAN,basis,unit,ptr,NAMES
from source_native import POSES,skin_matrices,deform
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=np.load(D/'private/native-evaluator-source.npz');grid=a['grid'];F=a['C_armcover_F'];selected=a['selected'];orig=a['C_armcover_P'];rig=(a['bones'],a['bind'],a['parent']);jacket={v:a['C_jacket_'+v]for v in ('P','F','J','W')}
models={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')};maps={k:np.load(D/'private'/f'{k}-rawmap.npz')for k in models};first={k:{n:np.unique(maps[k][n+'_raw'],return_index=True)[1]for n in NAMES}for k in models}
r=json.load(open(D/'evaluation.json'));rows=[]
for pose,adj in [('rest',{}),*POSES.items()]:
 p={}
 for k,m in models.items():
  p[k]={q.name.split('/')[0]:q.points[first[k][q.name.split('/')[0]]]for q in m.parts(clip=pose if adj else None,time=1 if adj else 0)}
 base=p['source']['C_armcover'];srcn=np.cross(base[F[:,1]]-base[F[:,0]],base[F[:,2]]-base[F[:,0]]);srca=np.linalg.norm(srcn,axis=1);native=exact(base,F,selected);nb=cross_exact(base,F,p['source']['SiroinoSotai_PC'],a['SiroinoSotai_PC_F'],selected_a=selected)
 rec={'pose':pose,'source_self_count':len(native),'source_body_count':len(nb)}
 for k in ('A','B'):
  q=p[k]['C_armcover'];cross=np.cross(q[F[:,1]]-q[F[:,0]],q[F[:,2]]-q[F[:,0]]);op=np.flatnonzero(selected&(srca>=1e-12)&((srcn*cross).sum(1)<0))
  new=sorted(set(map(tuple,exact(q,F,selected)))-set(map(tuple,native)));nbody=sorted(set(map(tuple,cross_exact(q,F,p['source']['SiroinoSotai_PC'],a['SiroinoSotai_PC_F'],selected_a=selected)))-set(map(tuple,nb)))
  ro={'opposite_facet_IDs':[int(x)for x in op],'opposite_details':[],'new_self_pair_count':len(new),'new_body_pair_count':len(nbody)}
  for j in op:
   ro['opposite_details'].append({'face_ID':int(j),'rest_face_centroid_m':orig[F[j]].mean(0).tolist(),'posed_source_area_mm2':float(srca[j]*5e5),'posed_candidate_area_mm2':float(np.linalg.norm(cross[j])*5e5),'normalized_dot':float(unit(srcn[j])@unit(cross[j]))})
  for n,ls in [('new_self',new),('new_body',nbody)]:
   if ls:
    fids=np.array(ls);ix=fids[:,0]
    if n=='new_self':ix=fids[selected[fids]] # take actual modified patch face witnesses only
    xyz=orig[F[ix]].mean(1)
    ro[n]={'pair_IDs':[list(map(int,x))for x in ls],'patch_rest_centroid_min_m':xyz.min(0).tolist(),'patch_rest_centroid_max_m':xyz.max(0).tolist(),'patch_rest_centroid_med_m':np.median(xyz,axis=0).tolist()}
  rec[k]=ro
 rows.append(rec)
# Exact worst held owner view from previously scored actual source; physical CPU owner roles.
vmin=min((v['iou'],row['pose'],v['angle'])for row in r['states']for v in row['B']['views']if v['qualified']);_,pose,view=vmin;adj=POSES.get(pose,{})
origin=np.array(r['native_source_camera_centers'][pose]);lib=C.CDLL(sys.argv[2]);lib.raster.argtypes=[C.c_int,*([C.c_void_p]*4),C.c_int,C.c_void_p,C.c_void_p,*([C.c_double]*4),*([C.c_void_p]*6)]
def render(k):
 p={q.name.split('/')[0]:q.points[first[k][q.name.split('/')[0]]]for q in models[k].parts(clip=pose if adj else None,time=1 if adj else 0)}
 j=deform(jacket,skin_matrices(rig,adj));pp=[];ff=[];own=[];o=0;names0={'SiroinoSotai_PC':0,'C_inner':1,'C_armcover':2,'C_jacket':4}
 for n,pts,fc in [(n,p[n],a[n+'_F'])for n in NAMES]+[('C_jacket',j,jacket['F'])]:
  pp.append(pts);ff.append(fc+o);o+=len(pts);own.append(np.where(selected,3,2)if n=='C_armcover'else np.full(len(fc),names0[n]))
 P=np.vstack(pp);F=np.ascontiguousarray(np.vstack(ff),'i4');owner=np.ascontiguousarray(np.concatenate(own),'i4');B=basis(*view);X=(P-origin)@B;X[:,:2]*=S/SPAN;X[:,1]*=-1;X[:,:2]+=S/2;X=np.ascontiguousarray(X,'f8')
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for j in range(3):np.add.at(N,F[:,j],n)
 N=np.ascontiguousarray(unit(N)@B);fn=np.ascontiguousarray(unit(n)@B);L=unit(np.array([-.4,.65,1.]));dep=np.full((S,S),-np.inf);ids=np.full((S,S),-1,'i4');face=ids.copy();ims=[np.full((S,S),245,'u1')for _ in range(3)]
 lib.raster(S,ptr(X),ptr(N),ptr(fn),ptr(F),len(F),ptr(owner),ptr(L),.38,.62,.62,.55,ptr(dep),ptr(ids),ptr(face),*[ptr(q)for q in ims]);return ids,ims[0]
data={k:render(k)for k in models};source=data['source'][0]==3;names=['background','body','inner','other sleeve','selected patch','jacket'];colors=np.array([[245,244,240],[186,162,144],[132,144,159],[142,144,145],[77,157,195],[89,90,91]],float)/255
fig,axs=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
vmin2={}
for ax,k in zip(axs,models):
 ids,im=data[k];img=colors[ids+1];sh=im/255
 # actual owner diagnostic, source contour overlay
 ax.imshow(img);ax.contour(source.astype(int),levels=[.5],colors=['#ce4638'],linewidths=.65);ax.set_axis_off();ax.set_title(k+' actual owner + source selected border (red)')
 if k!='source':
  lost=source&(ids!=3);vis={names[j+1]:int((lost&(ids==j)).sum())for j in range(-1,5)if (lost&(ids==j)).any()};vmin2[k]={'source_visible_pixels_lost':int(lost.sum()),'actual_occluding_or_background_owner':vis}
fig.suptitle(f'Actual worst held native visibility, {pose}, camera about X {view[0]}° / tilt {view[1]}°; not a fit',fontsize=13);fig.savefig(D/'actual-worst-mask.png',dpi=145);plt.close(fig)
out={'physical_rows':rows,'worst_held_pose':pose,'worst_camera':view,'worst_B_iou':vmin[0],'lost_source_visible_pixels_by_actual_candidate_owner':vmin2,'source_owner_mask_count':int(source.sum()),'scope':'Exact already-scored native geometry and fixed camera, new pair witness centroids and true CPU owner; not a candidate repair or source view re-selection'}
(D/'failure-diagnosis.json').write_text(json.dumps(out,indent=2)+'\n');print(vmin2)
