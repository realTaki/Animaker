"""Actual selected source whole-scene unlit RGB renderer; only observed RGB and owner mask exported."""
import argparse,hashlib,io,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
from posed_glb import PosedGLB
from render_views import Camera,raster
SHA='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
S=512
OWNERS=(2,13,14)
QUAL=((28,9),(115,-7),(207,11),(283,-9))
HELD=((17.5,6),(58,-10),(103,13),(151,-9),(193,7),(237,-13),(278,10),(322,-6))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def srgb2lin(x):
 x=np.asarray(x,float);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def rgb8(x):
 x=np.maximum(x,0);z=np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055);return np.rint(255*np.clip(z,0,1)).astype('u1')
def sample(U,atlas):
 h,w=atlas.shape[:2];x=np.clip(U[:,0]*w-.5,0,w-1);y=np.clip(U[:,1]*h-.5,0,h-1);x0=x.astype(int);y0=y.astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1);a=x-x0;b=y-y0
 return atlas[y0,x0]*(1-a)[:,None]*(1-b)[:,None]+atlas[y0,x1]*a[:,None]*(1-b)[:,None]+atlas[y1,x0]*(1-a)[:,None]*b[:,None]+atlas[y1,x1]*a[:,None]*b[:,None]
def native(source):
 assert sha(source)==SHA
 m=PosedGLB(source);parts={z.name:z for z in m.parts()};P=[];F=[];U=[];L=[];M=[];off=0;atlas={}
 for i,mat in enumerate(m.doc['materials']):
  assert mat.get('alphaMode','OPAQUE')=='OPAQUE' and mat.get('doubleSided') and 'KHR_materials_unlit'in mat['extensions']
  e=mat['pbrMetallicRoughness'];assert e['baseColorFactor']==[1,1,1,1]
  t=e['baseColorTexture'];assert int(t.get('texCoord',0))==0
  tf=t.get('extensions',{}).get('KHR_texture_transform',{});assert tf.get('offset',[0,0])==[0,0] and tf.get('scale',[1,1])==[1,1] and tf.get('rotation',0)==0
  tex=m.doc['textures'][t['index']];im=m.doc['images'][tex['source']];bv=m.doc['bufferViews'][im['bufferView']];o=bv.get('byteOffset',0);atlas[i]=srgb2lin(np.asarray(Image.open(io.BytesIO(bytes(m.file.bin[o:o+bv['byteLength']]))).convert('RGB'),float)/255)
 center=None
 for n,_,name,r in m.surfaces():
  mat=r['material'];f=m.triangles(name,r);u,iv=np.unique(f,return_inverse=True);F0=iv.reshape(-1,3);Q=parts[name].points[u];A=r['attributes'];uv=m.array(A['TEXCOORD_0'])[u];orig=m.array(A['POSITION'])[u]
  assert uv.min()>0 and uv.max()<1
  if mat==1:
   V,ii,rev=np.unique(orig,axis=0,return_index=True,return_inverse=True);g=rev[F0];es=np.vstack([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);nc,cl=connected_components(coo_matrix((np.ones(len(es),'u1'),tuple(es.T)),shape=(len(V),len(V))).tocsr(),directed=False);sz=np.bincount(cl[g[:,0]]);order=sorted(range(nc),key=lambda i:(-int(sz[i]),float(V[cl==i,0].mean()),i));ll=np.empty(nc,int);ll[order]=np.arange(1,nc+1);lab=ll[cl[g[:,0]]];assert [int(np.sum(lab==i))for i in OWNERS]==[1330,264,264];center=(Q.min(0)+Q.max(0))/2;span=np.ptp(Q,axis=0).max()*1.25
  else:lab=np.zeros(len(F0),int)
  P.append(Q);F.append(F0+off);U.append(uv);L.append(lab);M.append(np.full(len(F0),mat));off+=len(Q)
 assert center is not None and len(atlas)==5
 return np.vstack(P),np.vstack(F),np.vstack(U),np.r_[tuple(L)],np.r_[tuple(M)],atlas,center,span
def capture(P,F,U,L,M,atlas,cam,return_hit=False):
 h,b,_=raster(cam(P),F,cam.size,False);visible=h>=0;owner=np.zeros((S,S),'u1');owner[visible]=L[h[visible]]
 I=np.full((S,S,3),247,'u1')
 for mat,tex in atlas.items():
  k=visible.copy();k[visible]=M[h[visible]]==mat;f=F[h[k]];uv=np.einsum('nij,ni->nj',U[f],b[k]);I[k]=rgb8(sample(uv,tex))
 if return_hit:return I,owner,h
 return I,owner
def run(source,out,split):
 D=Path(out);D.mkdir(parents=True,exist_ok=True);t=time.monotonic()
 P,F,U,L,M,atlas,center,span=native(source);cams=QUAL if split=='qual'else HELD;rec={'source_sha256':SHA,'actual_native_scene_T':len(F),'source_original_unlit_materials':len(atlas),'selected_owner_T':{str(i):int((L==i).sum())for i in OWNERS},'views':[],'split':split}
 for j,(yaw,pitch)in enumerate(cams):
  c=Camera(center,span,yaw,pitch,size=(S,S));rgb,own=capture(P,F,U,L,M,atlas,c)
  pf=D/f'v{j}-rgb.png';pm=D/f'v{j}-owners.png';Image.fromarray(rgb).save(pf);Image.fromarray(own).save(pm)
  rec['views'].append({'index':j,'yaw_pitch':[yaw,pitch],'camera':c.describe(),'rgb_sha256':sha(pf),'mask_sha256':sha(pm),'visible_selected_counts':{str(i):int((own==i).sum())for i in OWNERS}})
  print('actual full context',split,j,yaw,pitch,rec['views'][-1]['visible_selected_counts'],flush=True)
 rec['capture_seconds']=time.monotonic()-t;dump(D/'receipt.json',rec)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');p.add_argument('split',choices=['qual','held']);a=p.parse_args();run(a.source,a.out,a.split)
