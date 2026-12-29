"""Ordinary source/A/B native rig GLBs, original right sleeve full topology retained."""
import sys,json,hashlib,struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from source_native import POSES
D=Path(__file__).resolve().parent
NAMES=['SiroinoSotai_PC','C_inner','C_armcover']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)
def normals(P,F):
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);a=np.zeros_like(P)
 for i in range(3):np.add.at(a,F[:,i],n)
 return unit(a)
def export(label,a,patch):
 bones=a['bones'].tolist();B=a['bind'];par=a['parent'];T=[];Q=[];S=[];L=[]
 for i,b in enumerate(B):
  x=np.linalg.inv(B[par[i]])@b if par[i]>=0 else b.copy();t=x[:3,3];s=np.linalg.norm(x[:3,:3],axis=0);q=Rotation.from_matrix(x[:3,:3]/s);T.append(t);Q.append(q.as_quat());S.append(s);v=np.eye(4);v[:3,:3]=q.as_matrix()*s;v[:3,3]=t;L.append(v)
 G={}
 def place(i):
  if i not in G:G[i]=place(int(par[i]))@L[i]if par[i]>=0 else L[i]
  return G[i]
 residual=np.max(np.abs(B-np.array([place(i)for i in range(len(B))])));assert residual<1e-5
 doc={'asset':{'version':'2.0','generator':'Animake Q9/e3 actual source-known native half-sleeve chart'},'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'scenes':[],'scene':0,'skins':[],'animations':[],'materials':[]}
 for nm,c in [('Actual body',[.74,.64,.57,1]),('Actual inner garment',[.30,.36,.42,1]),('Actual sleeve diagnostic chart',[1,1,1,1])]:
  doc['materials'].append({'name':nm,'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':c,'metallicFactor':0,'roughnessFactor':.85}})
 buf=bytearray()
 def acc(z,typ,tar=None,mm=False):
  z=np.ascontiguousarray(z);buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(z.tobytes());x={'buffer':0,'byteOffset':o,'byteLength':z.nbytes}
  if tar:x['target']=tar
  vi=len(doc['bufferViews']);doc['bufferViews'].append(x);d={'bufferView':vi,'componentType':{'<f4':5126,'<u4':5125,'<u2':5123}[z.dtype.str],'count':len(z),'type':typ}
  if mm:d['min']=z.reshape(len(z),-1).min(0).astype(float).tolist();d['max']=z.reshape(len(z),-1).max(0).astype(float).tolist()
  k=len(doc['accessors']);doc['accessors'].append(d);return k
 roots=[]
 for i,nm in enumerate(bones):
  n={'name':nm,'translation':T[i].tolist(),'rotation':Q[i].tolist(),'scale':S[i].tolist()};ch=np.where(par==i)[0]
  if len(ch):n['children']=ch.tolist()
  if par[i]<0:roots.append(i)
  doc['nodes'].append(n)
 ib=acc(np.linalg.inv(B).transpose(0,2,1).reshape(-1,16).astype('<f4'),'MAT4')
 doc['skins']=[{'name':'Actual Akane native 107 joint source rig','joints':list(range(len(bones))),'inverseBindMatrices':ib,'skeleton':roots[0]}]
 maps={};rep={}
 for mat,p in enumerate(NAMES):
  P,F,U,N,J,W=(a[p+'_'+k]for k in ('P','F','UV','N','J','W'));new=P.copy()
  assert J.shape[1]==4
  if p=='C_armcover':
   grid=a['grid']
   if patch is not None:new[grid]=patch
   # Unchanged original native boundary and complement.
   rim=np.unique(np.r_[grid[0],grid[-1],grid[:,0],grid[:,-1]]);assert np.array_equal(new[rim],P[rim])
   assert np.array_equal(new[np.setdiff1d(np.arange(len(P)),grid.ravel())],P[np.setdiff1d(np.arange(len(P)),grid.ravel())])
  fn=F.ravel();uv=U.reshape(-1,U.shape[2],2).astype('<f4');nor=N.reshape(-1,3).astype('<f4')
  if p=='C_armcover':
   selected=a['selected'];color=np.where(selected[:,None],np.array([.28,.57,.75,1]),np.array([.57,.59,.62,1]));color=np.repeat(color,3,0).astype('<f4')
  else:color=np.ones((len(fn),4),'<f4')
  # Keep the split domain identical for all A/B/source (source authored UVs/normals and face owner color).
  composite=np.c_[fn.astype(float),uv.reshape(len(fn),-1).astype(float),nor.astype(float),color.astype(float)]
  _,first,inv=np.unique(composite,axis=0,return_index=True,return_inverse=True);ix=inv.reshape(-1,3).astype('<u4');raw=fn[first];assert np.array_equal(raw[ix],F)
  P0=new[raw].astype('<f4');J0=J[raw].astype('<u2');W0=W[raw].astype('<f4')
  change=normals(new,F)-normals(P,F);nn=unit(nor[first].astype(float)+change[raw]).astype('<f4')
  attrs={'POSITION':acc(P0,'VEC3',34962,True),'NORMAL':acc(nn,'VEC3',34962),'JOINTS_0':acc(J0,'VEC4',34962),'WEIGHTS_0':acc(W0,'VEC4',34962)}
  for k in range(U.shape[2]):attrs[f'TEXCOORD_{k}']=acc(uv[first,k],'VEC2',34962)
  if p=='C_armcover':attrs['COLOR_0']=acc(color[first],'VEC4',34962)
  doc['meshes'].append({'name':p,'primitives':[{'attributes':attrs,'indices':acc(ix.ravel(),'SCALAR',34963),'material':mat}]});doc['nodes'].append({'name':p,'mesh':mat,'skin':0})
  maps[p+'_raw']=raw;maps[p+'_split_faces']=ix;rep[p]={'raw_V':len(P),'render_V':len(raw),'T':len(F),'UVsets':U.shape[2]}
 doc['scenes']=[{'nodes':roots+list(range(len(bones),len(bones)+len(NAMES)))}]
 ti=acc(np.array([0,1,2],'<f4'),'SCALAR',None,True)
 for nm,ps in POSES.items():
  chans=[];samps=[]
  for joint,(axis,ang)in ps.items():
   j=bones.index(joint);v=Rotation.from_quat(Q[j])*Rotation.from_euler(axis,ang,degrees=True);w=acc(np.array([Q[j],v.as_quat(),Q[j]],'<f4'),'VEC4');k=len(chans);chans.append({'sampler':k,'target':{'node':j,'path':'rotation'}});samps.append({'input':ti,'output':w,'interpolation':'LINEAR'})
  doc['animations'].append({'name':nm,'channels':chans,'samplers':samps})
 doc['buffers']=[{'byteLength':len(buf)}];js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
 data=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 path=D/'private'/f'{label}.glb';path.write_bytes(data);np.savez_compressed(D/'private'/f'{label}-rawmap.npz',**maps)
 return {'label':label,'sha256':sha(path),'rawmap_sha256':sha(D/'private'/f'{label}-rawmap.npz'),'source_native_rig_bind_TRS_error':float(residual),'joints':len(bones),'meshes':rep,'diagnostic_native_animations':list(POSES)}
def main():
 a=np.load(D/'private/native-evaluator-source.npz');out=[export(n,a,None if n=='source'else np.load(D/'private'/f'{n}-patch.npz')['P'])for n in ('source','A','B')]
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
