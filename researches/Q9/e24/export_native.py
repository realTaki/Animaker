"""Actual source/A/B ordinary full8 GLB and stock static full8 posed snapshots, exact real native topology."""
import json,struct,hashlib
from pathlib import Path
import numpy as np
from native_rig import local_trs,altered,CLIPS
D=Path(__file__).resolve().parent
NAMES=['Skirt','Panties','Cloth','Socks','SiroinoSotai_PC']
COLORS=[[.54,.63,.76,1],[.37,.40,.46,1],[.65,.64,.68,1],[.40,.44,.50,1],[.76,.65,.57,1]]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)
def normal(p,f):
 n=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]);a=np.zeros_like(p)
 for k in range(3):np.add.at(a,f[:,k],n)
 return unit(a)
def export(label,a,skirt,*,static_pose=None):
 native=static_pose is None
 doc={'asset':{'version':'2.0','generator':'Animake actual Q9/e24 native skirt periodic chart'},'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'scenes':[],'scene':0,'materials':[]}
 for name,c in zip(NAMES,COLORS):doc['materials'].append({'name':name,'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':c,'metallicFactor':0.,'roughnessFactor':.85}})
 buf=bytearray()
 def acc(z,typ,tar=None,mm=False):
  z=np.ascontiguousarray(z);buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(z.tobytes());x={'buffer':0,'byteOffset':o,'byteLength':z.nbytes}
  if tar:x['target']=tar
  vi=len(doc['bufferViews']);doc['bufferViews'].append(x);d={'bufferView':vi,'componentType':{'<f4':5126,'<u4':5125,'<u2':5123}[z.dtype.str],'count':len(z),'type':typ}
  if mm:d['min']=z.reshape(len(z),-1).min(0).astype(float).tolist();d['max']=z.reshape(len(z),-1).max(0).astype(float).tolist()
  i=len(doc['accessors']);doc['accessors'].append(d);return i
 roots=[];residual=0.;bones=a['bones'].tolist();B=a['bind'];par=a['parent'];trs=local_trs(a);L=[]
 if native:
  for i,(n,(t,q,s))in enumerate(zip(bones,trs)):
   v=np.eye(4);v[:3,:3]=q.as_matrix()*s;v[:3,3]=t;L.append(v)
   z={'name':n,'translation':t.tolist(),'rotation':q.as_quat().tolist(),'scale':s.tolist()};ch=np.flatnonzero(par==i)
   if len(ch):z['children']=ch.tolist()
   if par[i]<0:roots.append(i)
   doc['nodes'].append(z)
  G={}
  def place(i):
   if i not in G:G[i]=place(int(par[i]))@L[i]if par[i]>=0 else L[i]
   return G[i]
  residual=float(np.max(np.abs(B-np.array([place(i)for i in range(len(B))]))));assert residual<1e-6
  doc['skins']=[{'name':'Actual union 77 native joints, all positive normalized influences','joints':list(range(len(B))),'inverseBindMatrices':acc(np.linalg.inv(B).transpose(0,2,1).reshape(-1,16).astype('<f4'),'MAT4'),'skeleton':roots[0]}]
 start=len(doc['nodes']);maps={};receipt={}
 for mat,n in enumerate(NAMES):
  P,F,U,N,J,W=(a[n+'_'+k]for k in ('P','F','UV','N','J','W'));p=(skirt if n=='Skirt' else P)if native else static_pose[n];raw0=F.ravel();uv=U.reshape(-1,U.shape[2],2).astype('<f4');nor=N.reshape(-1,3).astype('<f4')
  # Same raw-index and actual UV split domain; skirt shading uses the actual geometric normal field in ALL arms (source too).
  # Source-corner normal split for other untouched contexts native only; static snapshots all use geometric normals.
  flags=np.c_[raw0,uv.reshape(len(raw0),-1),nor] if n!='Skirt' and native else np.c_[raw0,uv.reshape(len(raw0),-1)]
  _,first,inv=np.unique(flags,axis=0,return_index=True,return_inverse=True);ix=inv.reshape(-1,3).astype('<u4');raw=raw0[first];assert np.array_equal(raw[ix],F)
  nn=nor[first].astype('<f4')if native and n!='Skirt'else normal(p,F)[raw].astype('<f4');P0=p[raw].astype('<f4');attrs={'POSITION':acc(P0,'VEC3',34962,True),'NORMAL':acc(nn,'VEC3',34962)}
  for i in range(U.shape[2]):attrs[f'TEXCOORD_{i}']=acc(uv[first,i],'VEC2',34962)
  if native:
   assert J.shape[1] in (4,8)
   for i in range(J.shape[1]//4):
    attrs[f'JOINTS_{i}']=acc(J[raw,4*i:4*i+4].astype('<u2'),'VEC4',34962);attrs[f'WEIGHTS_{i}']=acc(W[raw,4*i:4*i+4].astype('<f4'),'VEC4',34962)
  doc['meshes'].append({'name':n,'primitives':[{'attributes':attrs,'indices':acc(ix.ravel(),'SCALAR',34963),'material':mat}]});node={'name':n,'mesh':mat}
  if native:node['skin']=0
  doc['nodes'].append(node);maps[n+'_raw']=raw;maps[n+'_split_faces']=ix;receipt[n]={'V':len(P),'split_V':len(raw),'T':len(F),'UVsets':U.shape[2],'native_weight_slots':J.shape[1]if native else 0}
 doc['scenes']=[{'nodes':roots+list(range(start,len(doc['nodes'])))}]
 if native:
  doc['animations']=[];ti=acc(np.array([0,1,2],'<f4'),'SCALAR',None,True)
  for n,poses in CLIPS.items():
   if not poses:continue
   chans=[];samps=[]
   for bone,ops in poses.items():
    j=bones.index(bone);q=trs[j][1];qq=altered(q,ops);w=acc(np.array([q.as_quat(),qq.as_quat(),q.as_quat()],'<f4'),'VEC4');k=len(chans);chans.append({'sampler':k,'target':{'node':j,'path':'rotation'}});samps.append({'input':ti,'output':w,'interpolation':'LINEAR'})
   doc['animations'].append({'name':n,'channels':chans,'samplers':samps})
 doc['buffers']=[{'byteLength':len(buf)}];js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4));data=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 f=D/'private'/f'{label}.glb';f.write_bytes(data);np.savez_compressed(D/'private'/f'{label}-rawmap.npz',**maps)
 return {'label':label,'sha256':sha(f),'rawmap_sha256':sha(D/'private'/f'{label}-rawmap.npz'),'native_full8':native,'rig_TRS_rebuild_max':residual,'meshes':receipt}
def main():
 (D/'private').mkdir(exist_ok=True,mode=0o700);a=np.load(D/'private-native-source.npz')
 out=[export(n,a,a['Skirt_P']if n=='source'else np.load(D/f'private-{n}.npz')['P'])for n in ('source','A','B')]
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
