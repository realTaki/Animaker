"""Actual native renderer; source truth separated from image-only observations."""
import sys,json,hashlib,io,time
from pathlib import Path
from PIL import Image
import numpy as np
from common import S,Y,Q,H,LIGHT,CHECK,unit,srgb2lin,toRGB,angle
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa');sys.path.insert(0,str(R));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC=Path('${ANIMAKE_PRIOR_HAIR_RIDGE_STUDY}/private-Akane.vrm');x=np.load('${ANIMAKE_HAIR_SOURCE_QUALIFICATION}/private-native-hair.npz');assert sha(SRC)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
def source():
 m=PosedGLB(SRC);parts={z.name:z for z in m.parts()};mat=m.doc['materials'][1]
 assert 'KHR_materials_unlit'in mat['extensions'] and 'normalTexture'not in mat and mat['alphaMode']=='OPAQUE' and mat['doubleSided']
 P=x['P'];F=x['F'];U=x['U'];L=x['physical_label'];assert int((L==3).sum())==1330 and int((L==4).sum())==1140
 for n,_,name,r in m.surfaces():
  if r['material']!=1:continue
  node=m.nodes[n];skin=m.doc['skins'][node['skin']];place=m.world();move=np.array([place[j]for j in skin['joints']])@m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);at=r['attributes'];j=m.array(at['JOINTS_0']).astype(int);w=m.array(at['WEIGHTS_0']);u=x['source_raw_index'];M=np.einsum('vj,vjab->vab',w[u]/w[u].sum(1,keepdims=True),move[j[u]])
  assert np.array_equal(m.array(at['NORMAL'])[u],x['N']) and np.array_equal(m.array(at['TEXCOORD_0'])[u],U)
  assert np.array_equal(parts[name].points[u],P)
  actual=np.einsum('vab,vb->va',M[:,:3,:3],x['original_P'])+M[:,:3,3];N=unit(np.einsum('vab,vb->va',M[:,:3,:3],x['N']));I=np.linalg.inv(M[:,:3,:3]).transpose(0,2,1);N2=unit(np.einsum('vab,vb->va',I,x['N']));qual={'native_part':name,'source_P_max_mm':float(np.abs(actual-P).max()*1000),'native_normal_transport_vs_inverse_transpose_max_deg':float(angle(N,N2).max()),'source_native_normal_exact':True,'source_native_UV_exact':True,'actual_target_T':{str(i):int((L==i).sum())for i in (3,4)},'min_skin_singular':float(np.linalg.svd(M[:,:3,:3],compute_uv=False).min()),'max_skin_singular':float(np.linalg.svd(M[:,:3,:3],compute_uv=False).max())}
 assert qual['source_P_max_mm']<=.0001 and qual['native_normal_transport_vs_inverse_transpose_max_deg']<=.01
 assert np.allclose(mat['pbrMetallicRoughness']['baseColorFactor'],[1,1,1,1]);t=mat['pbrMetallicRoughness']['baseColorTexture'];tf=t.get('extensions',{}).get('KHR_texture_transform',{});assert tf.get('offset',[0,0])==[0,0]and tf.get('scale',[1,1])==[1,1]
 tex=m.doc['textures'][t['index']];im=m.doc['images'][tex['source']];bv=m.doc['bufferViews'][im['bufferView']];o=bv.get('byteOffset',0);atlas=srgb2lin(np.asarray(Image.open(io.BytesIO(bytes(m.file.bin[o:o+bv['byteLength']]))).convert('RGB'),float)/255)
 cp=[];cf=[];off=0
 for nd,_,name,r in m.surfaces():
  if r['material']==1:continue
  z=parts[name];cp.append(z.points);cf.append(z.triangles+off);off+=len(z.points)
 cp=np.vstack(cp);cf=np.vstack(cf)
 G=unit(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]))
 _,inv=np.unique(x['original_P'],axis=0,return_inverse=True);WF=inv[F];E=np.sort(np.stack([WF[:,[0,1]],WF[:,[1,2]],WF[:,[2,0]]],axis=1).reshape(-1,2),axis=1);ed,idx,count=np.unique(E,axis=0,return_inverse=True,return_counts=True);owner=np.repeat(np.arange(len(F)),3);ix=np.argsort(idx,kind='stable');e=idx[ix];own=owner[ix];i=np.flatnonzero((e[:-1]==e[1:])&(count[e[:-1]]==2));a,b=own[i],own[i+1];adj=np.unique(np.minimum(a,b)*len(F)+np.maximum(a,b))
 return P,F,U,L,N,G,cp,cf,atlas,adj,qual
def uv_rgb(U,atlas):
 h,w=atlas.shape[:2];x=np.clip(U[:,0]*w-.5,0,w-1);y=np.clip(U[:,1]*h-.5,0,h-1);x0=x.astype(int);y0=y.astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1);a=x-x0;b=y-y0
 return atlas[y0,x0]*(1-a)[:,None]*(1-b)[:,None]+atlas[y0,x1]*a[:,None]*(1-b)[:,None]+atlas[y1,x0]*(1-a)[:,None]*b[:,None]+atlas[y1,x1]*a[:,None]*b[:,None]
def main(split,checkonly=False):
 start=time.monotonic()
 P,F,U,L,N,G,cp,cf,atlas,adj,qual=source();c0=(P.min(0)+P.max(0))/2;span=float(np.ptp(P,axis=0).max()*1.2);names=Q if split=='qual'else H
 out=D/'observed'/split;truth=D/'evaluator-private'/split;out.mkdir(parents=True,exist_ok=True);truth.mkdir(parents=True,exist_ok=True)
 if checkonly:
  assert split=='held'
  for k in range(len(names)):
   f=truth/f'v{k}-native.npz';assert f.exists()
   d=np.load(f);mask=d['target']>0;al=d['albedo'];nn=d['nativeN']
   for j,light in enumerate(CHECK):
    z=np.full((S,S,3),247,'u1');z[mask]=toRGB(al[mask]*np.maximum(nn[mask]@light,0)[:,None]);Image.fromarray(z).save(truth/f'v{k}-withheld-light{j}.png')
  return
 receipt={'source_sha256':sha(SRC),'source_native_qualification':qual,'source_prep_exact':True,'source_full_hair_bounds_gauge':{'center_m':c0.tolist(),'height_m':span},'lights':LIGHT.tolist(),'views':[],'split':split}
 for k,(yaw,pitch)in enumerate(names):
  c=Camera(c0,span,yaw,pitch,size=(S,S));assert c.distance is None;h,b,dep=raster(c(P),F,c.size,False);hc,_,dc=raster(c(cp),cf,c.size,False);visible=(h>=0)&(dep>dc+1e-8);owner=np.zeros((S,S),'u1');owner[visible]=L[h[visible]];target=np.where(np.isin(owner,[3,4]),owner,0).astype('u1');mask=target>0
  idx=h[mask];b0=b[mask];tri=F[idx];ncam=unit(np.einsum('nij,ni->nj',N[tri],b0)@c.axes.T);gcam=G[idx]@c.axes.T;sign=np.where(gcam[:,2]>=0,1.,-1.);ncam*=sign[:,None];gcam*=sign[:,None]
  rgb=uv_rgb(np.einsum('nij,ni->nj',U[tri],b0),atlas);position=np.einsum('nij,ni->nj',P[tri],b0)
  alb=np.zeros((S,S,3),float);nativeN=alb.copy();geometricN=alb.copy();nativeP=alb.copy();alb[mask]=rgb;nativeN[mask]=ncam;geometricN[mask]=gcam;nativeP[mask]=position
  np.savez_compressed(truth/f'v{k}-native.npz',target=target,nativeN=nativeN,geometricN=geometricN,nativeP=nativeP,albedo=alb,face=h.astype('i4'),adj=adj,faces=len(F),world_pixel_m=span/S)
  file=out/f'v{k}-target.png';Image.fromarray(target).save(file);hashes={file.name:sha(file)}
  for j,light in enumerate(LIGHT):
   img=np.full((S,S,3),247,'u1');img[mask]=toRGB(rgb*np.maximum(ncam@light,0)[:,None]);file=out/f'v{k}-light{j}.png';Image.fromarray(img).save(file);hashes[file.name]=sha(file)
  # Actual geometry/unlit comparison for later private board; never in observations.
  clay0=clay(cp,cf,hc,c);hair=clay(P,F,h,c);clay0[visible]=hair[visible];unlit=clay0.copy();unlit[mask]=toRGB(rgb);Image.fromarray(clay0).save(truth/f'v{k}-clay.png');Image.fromarray(unlit).save(truth/f'v{k}-actual-native-unlit.png')
  receipt['views'].append({'index':k,'yaw_pitch':[yaw,pitch],'camera':c.describe(),'source_visible_counts':{str(i):int((target==i).sum())for i in (3,4)},'observed_file_hashes':hashes})
 receipt['capture_seconds']=time.monotonic()-start;(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps({'split':split,'views':[z['source_visible_counts']for z in receipt['views']],'seconds':receipt['capture_seconds']},indent=2))
if __name__=='__main__':main(sys.argv[1],'--checkonly'in sys.argv)
