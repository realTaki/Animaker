"""Source-only actual nonselected hair/scalp support ray inventory at true native parting witness."""
from pathlib import Path
import numpy as np,json,hashlib,sys
qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster
from surface_metrics import dist_vec
src=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);m=PosedGLB(src);parts={p.name:p for p in m.parts()};q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);P=q['P'];F=q['F'];L=q['physical_label'];V,idx,iv=np.unique(q['original_P'],axis=0,return_index=True,return_inverse=True);Q=P[idx]
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ff=iv[F[L==1]];E=np.sort(np.stack([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]],axis=1).reshape(-1,2),axis=1);e,j,c=np.unique(E,axis=0,return_inverse=True,return_counts=True);own=np.repeat(np.arange(len(ff)),3);i=np.argsort(j,kind='stable');jj=j[i];oo=own[i];pa=np.c_[oo[:-1],oo[1:]][jj[:-1]==jj[1:]];n,l=connected_components(coo_matrix((np.ones(len(pa)),tuple(pa.T)),shape=(len(ff),len(ff))).tocsr(),directed=False);cnt=np.zeros(len(V),int)
for k in range(n):cnt[np.unique(ff[l==k])]+=1
point=Q[np.where(cnt==n)[0][0]];other=~np.isin(L,[1,6,7]);hair=F[other];hL=L[other];dd=dist_vec(point,P[hair]);p0=np.argmin(dd);out={'minimum_fixed_nonselected_pure_hair_distance_mm':float(np.sqrt(dd[p0])*1000),'closest_native_mass':int(hL[p0]),'actual_source_views':[]}
a=json.load(open('source-scout.json'));center=np.asarray([point[0],point[1]-.09,point[2]]);span=.31;S=512;pix=span/S
for x in a['root_visibility_and_body_ray']:
 yaw,pitch=x['yaw_pitch'];c=Camera(center,span,yaw,pitch,size=(S,S));h,_,de=raster(c(P),hair,c.size,False);r=c(point[None,:])[0];ix,iy=int(np.floor(r[0])),int(np.floor(r[1]));hit=0<=ix<S and 0<=iy<S and h[iy,ix]>=0
 zz=r[2]-de[iy,ix]if hit else None;out['actual_source_views'].append({'yaw_pitch':[yaw,pitch],'root_source_visible':x['root_actual_source_visible'],'scalp_body_intersects':x['known_body_ray_intersects'],'fixed_nonselected_pure_hair_intersects':bool(hit),'source_root_depth_vs_first_fixed_hair_ray_mm':float(zz*1000)if hit else None,'actual_first_fixed_hair_mass':int(hL[h[iy,ix]])if hit else None})
print(json.dumps(out,indent=2));Path('support-layer-scout.json').write_text(json.dumps(out,indent=2))
