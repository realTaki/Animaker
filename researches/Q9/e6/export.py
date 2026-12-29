"""Standard glTF native actual body + fitted torso, preserve actual indexed corner attributes."""
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import unit
D=Path(__file__).resolve().parent;AXES=['Chest_L','Spine_L'];POSES={'Bend':{'Spine':('x',20),'Chest':('x',10)},'Side':{'Spine':('z',15),'Chest':('z',10)}}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def normals(P,F):
 n=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);out=np.zeros_like(P)
 for j in range(3):np.add.at(out,F[:,j],n)
 return unit(out)
def emit(label,a,gkeys):
 bones=a['bones'].tolist();B=a['bind'];par=a['parent']
 T=[];Q=[];S=[];L=[]
 for i,b in enumerate(B):
  x=np.linalg.inv(B[par[i]])@b if par[i]>=0 else b
  t=x[:3,3];s=np.linalg.norm(x[:3,:3],axis=0);q=Rotation.from_matrix(x[:3,:3]/s);T.append(t);Q.append(q.as_quat());S.append(s);v=np.eye(4);v[:3,:3]=q.as_matrix()*s;v[:3,3]=t;L.append(v)
 G={}
 def place(i):
  if i not in G:G[i]=place(int(par[i]))@L[i] if par[i]>=0 else L[i]
  return G[i]
 residual=np.max(np.abs(B-np.array([place(i)for i in range(len(B))])));assert residual<1e-5
 doc={'asset':{'version':'2.0','generator':'Animake Q9/e6 actual native garment control test'},'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'scenes':[],'scene':0,'skins':[],'animations':[],'materials':[]}
 # Neutral clay diagnostic plus distinct garment owner material; no source textures copied.
 for nm,c in [('Actual source body',[.76,.63,.57,1]),('Actual source fitted torso',[.22,.39,.51,1])]:
  doc['materials'].append({'name':nm,'doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':c,'metallicFactor':0,'roughnessFactor':.88}})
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
 doc['skins']=[{'name':'Native Akane actual bind joints','joints':list(range(len(bones))),'inverseBindMatrices':ib}]
 if len(roots)==1:doc['skins'][0]['skeleton']=roots[0]
 maps={};report={}
 for mat,(p,keys) in enumerate([('body',a['body_keys']),('garment',gkeys)]):
  P,F,U,N,J,W=(a[p+'_'+k]for k in ('P','F','UV','N','J','W'));V=len(P)
  fn=F.ravel();uv=U.reshape(-1,U.shape[2],2).astype('<f4');nor=N.reshape(-1,3).astype('<f4')
  # Split only where the source authored per-corner UV/normal values differ.
  composite=np.c_[fn.astype(np.float64),uv.reshape(len(fn),-1).astype(float),nor.astype(float)]
  _,first,inv=np.unique(composite,axis=0,return_index=True,return_inverse=True);ix=inv.reshape(-1,3).astype('<u4');raw=fn[first]
  assert np.array_equal(raw[ix],F)
  P0=P[raw].astype('<f4');J0=J[raw].astype('<u2');W0=W[raw].astype('<f4');nn=unit(nor[first].astype(float)).astype('<f4')
  attrs={'POSITION':acc(P0,'VEC3',34962,True),'NORMAL':acc(nn,'VEC3',34962),'JOINTS_0':acc(J0,'VEC4',34962),'WEIGHTS_0':acc(W0,'VEC4',34962)}
  for j in range(U.shape[2]):attrs[f'TEXCOORD_{j}']=acc(uv[first,j],'VEC2',34962)
  Dn=normals(P,F);targets=[]
  for dd in keys:
   # Keep neutral custom normals, add geometric normal change at the same raw vertices.
   changed=normals(P+dd,F)-Dn;nn1=unit(nn.astype(float)+changed[raw]);dn=(nn1-nn).astype('<f4')
   targets.append({'POSITION':acc(dd[raw].astype('<f4'),'VEC3',34962,True),'NORMAL':acc(dn,'VEC3',34962)})
  doc['meshes'].append({'name':p,'weights':[0,0],'extras':{'targetNames':AXES,'sourceRawV':V},'primitives':[{'attributes':attrs,'indices':acc(ix.ravel(),'SCALAR',34963),'material':mat,'targets':targets}]})
  doc['nodes'].append({'name':p,'mesh':mat,'skin':0,'weights':[0,0]});maps[p+'_raw']=raw;maps[p+'_split_faces']=ix
  report[p]={'raw_V':V,'render_V':len(raw),'T':len(F),'uv_sets':U.shape[2],'neutral_norm_unit_max_error':float(np.max(np.abs(np.linalg.norm(nn,axis=1)-1))), 'weight_sum_error':float(np.max(np.abs(W0.sum(1)-1)))}
 doc['scenes']=[{'nodes':roots+[len(bones),len(bones)+1]}]
 ti=acc(np.array([0,1,2],'<f4'),'SCALAR',None,True)
 for nm,ps in POSES.items():
  chans=[];samps=[]
  for joint,(axis,ang)in ps.items():
   j=bones.index(joint);q=Rotation.from_quat(Q[j])*Rotation.from_euler(axis,ang,degrees=True);v=acc(np.array([Q[j],q.as_quat(),Q[j]],'<f4'),'VEC4');k=len(chans);chans.append({'sampler':k,'target':{'node':j,'path':'rotation'}});samps.append({'input':ti,'output':v,'interpolation':'LINEAR'})
  doc['animations'].append({'name':nm,'channels':chans,'samplers':samps})
 # Native editable morph animation using the actual named independent body axes.
 t=acc(np.array([0,1,2,3,4],'<f4'),'SCALAR',None,True);w=acc(np.array([[0,0],[1,0],[.65,.35],[0,1],[0,0]],'<f4').ravel(),'SCALAR')
 doc['animations'].append({'name':'ShapePreview','samplers':[{'input':t,'output':w,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':n,'path':'weights'}}for n in (len(bones),len(bones)+1)]})
 doc['buffers']=[{'byteLength':len(buf)}];js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
 data=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 path=D/'private'/f'{label}.glb';path.write_bytes(data);np.savez_compressed(D/'private'/f'{label}-raw-map.npz',**maps)
 return {'label':label,'glb_sha256':sha(path),'raw_map_sha256':sha(D/'private'/f'{label}-raw-map.npz'),'source_bind_TRS_max_residual':float(residual),'joints':len(bones),'root_count':len(roots),'native_diagnostic_clips':['Bend','Side','ShapePreview'],'meshes':report}
def main():
 ar=argparse.ArgumentParser();ar.add_argument('--truth',action='store_true');args=ar.parse_args();a=np.load(D/'private/fit-input.npz');out=[]
 for m in (['source']if args.truth else ['A','B']):
  k=np.load(D/'private'/('source-garment-keys.npz' if m=='source' else f'{m}-keys.npz'))['keys'];out.append(emit(m,a,k))
 (D/('source-export-receipt.json' if args.truth else 'candidate-export-receipt.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
