"""Reuse exact actual Q9/e7 geometry reader and pigment math, no model fitting."""
from pathlib import Path
import ast,sys,hashlib,io,json
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for z in iter(lambda:f.read(8*1024*1024),b''):h.update(z)
 return h.hexdigest()

def setup(repo):
 global PosedGLB,join,Camera,raster
 sys.path.insert(0,str(repo/'base/qa'))
 from posed_glb import PosedGLB,join
 from render_views import Camera,raster
 # The exactly existing primary RGB equations, not another renderer model.
 src=repo/'researches/Q9/e7/common.py';s=ast.parse(src.read_text());names={'components','unit','srgb','linear','mips','sample_bilin','sample_mip'}
 exec(compile(ast.Module(body=[v for v in s.body if isinstance(v,ast.FunctionDef)and v.name in names],type_ignores=[]),'prior-e7-common','exec'),globals())

def scene(path,texture=False):
 m=PosedGLB(path);g=next(x for x in m.surfaces()if x[2]=='Hair/0');pr=g[3];attrs={k:m.array(v)for k,v in pr['attributes'].items()}
 parts=m.parts();P,F,O=join(parts);hair=next(i for i,p in enumerate(parts)if p.name=='Hair/0')
 ti=np.flatnonzero(O==hair);loc=np.full(len(F),-1,int);loc[ti]=np.arange(len(ti))
 H=parts[hair];assert np.array_equal(H.triangles,m.triangles('Hair/0',pr))
 nc,lab=components(len(H.points),H.triangles);owner=np.full(len(F),-1,int);owner[ti]=lab[H.triangles[:,0]]
 col={'m':m,'attrs':attrs,'parts':parts,'P':P,'F':F,'O':O,'loc':loc,'owner':owner,
      'hairP':H.points,'hairF':H.triangles,'hairDouble':H.two_sided,'label':lab,'nc':nc,
      'cull':np.array([not p.two_sided for p in parts])[O],'UV':attrs['TEXCOORD_1'],'hairNode':g[0],'hairPrimitive':pr}
 if texture:
  mat=m.doc['materials'][pr['material']];x=mat['pbrMetallicRoughness']['baseColorTexture'];assert x['texCoord']==1
  tx=m.doc['textures'][x['index']];img=m.doc['images'][tx['source']];v=m.doc['bufferViews'][img['bufferView']];off=v.get('byteOffset',0)
  raw=m.file.bin[off:off+v['byteLength']]
  rgb=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
  col.update(texture=rgb,textureSHA=hashlib.sha256(raw).hexdigest(),materialIndex=pr['material'],textureIndex=x['index'],imageIndex=tx['source'])
 return col

def camera(cfg,yaw,pitch):
 return Camera(cfg['center'],cfg['span'],yaw,pitch,size=cfg['size'])

def render_geo(g,cam):
 xyz=cam(g['P']);p=xyz[g['F']];h,w=cam.size
 sel=(p[:,:,0].max(1)>=0)&(p[:,:,0].min(1)<=w)&(p[:,:,1].max(1)>=0)&(p[:,:,1].min(1)<=h)
 fid=np.flatnonzero(sel);hit,bary,near=raster(xyz,g['F'][fid],cam.size,g['cull'][fid])
 hit=np.where(hit>=0,fid[np.maximum(hit,0)],-1);loc=np.where(hit>=0,g['loc'][np.maximum(hit,0)],-1);owner=np.where(hit>=0,g['owner'][np.maximum(hit,0)],-1)
 return dict(hit=hit,local=loc,owner=owner,bary=bary,near=near)

def albedo(g,cam,r,mm):
 # Preserve Q9/e7 source RGB sampling convention including true mip footprint.
 uv=g['UV'];F=g['hairF'];xx=cam(g['hairP'])[:,:2];p=xx[F];v=uv[F]
 d0=p[:,1]-p[:,0];d1=p[:,2]-p[:,0];u0=v[:,1]-v[:,0];u1=v[:,2]-v[:,0]
 den=d0[:,0]*d1[:,1]-d0[:,1]*d1[:,0];nz=abs(den)>1e-10
 dux=np.divide(d1[:,1,None]*u0-d0[:,1,None]*u1,den[:,None],out=np.zeros_like(u0),where=nz[:,None]);duy=np.divide(-d1[:,0,None]*u0+d0[:,0,None]*u1,den[:,None],out=np.zeros_like(u0),where=nz[:,None])
 lod=np.log2(np.maximum(np.maximum(np.linalg.norm(dux,axis=1),np.linalg.norm(duy,axis=1))*mm[0].shape[0],1))
 good=r['owner']>=0;ids=r['local'][good];q=np.einsum('ij,ijk->ik',r['bary'][good],uv[F[ids]])
 rgb=np.zeros((*cam.size,3),np.uint8);rgb[good]=np.rint(np.clip(srgb(sample_mip(mm,q,lod[ids])),0,1)*255).astype(np.uint8)
 return rgb

def rect(g,k,S):
 uv=g['UV'][g['label']==k];lo=np.rint(uv.min(0)*S-.5).astype(int);hi=np.rint(uv.max(0)*S+.5).astype(int)
 return [int(v)for v in [lo[0],lo[1],hi[0],hi[1]]]
