"""Private native GLB encoding of exact original or source-index subset. No source FBX edit."""
import json,struct,hashlib,zipfile,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from reduce import repair
from source import ZIP
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def trs(B,parent):
 local=[];T=[];Q=[];S=[]
 for i,b in enumerate(B):
  x=np.linalg.inv(B[parent[i]])@b if parent[i]>=0 else b
  t=x[:3,3];s=np.linalg.norm(x[:3,:3],axis=0);q=Rotation.from_matrix(x[:3,:3]/s);T.append(t);Q.append(q.as_quat());S.append(s);y=np.eye(4);y[:3,:3]=q.as_matrix()*s;y[:3,3]=t;local.append(y)
 worlds={}
 def place(i):
  if i not in worlds:worlds[i]=place(int(parent[i]))@local[i]if parent[i]>=0 else local[i]
  return worlds[i]
 G=np.array([place(i)for i in range(len(B))]);return np.array(T),np.array(Q),np.array(S),G
def make(name,source,sel=None):
 a=np.load(D/(source+'-source-private.npz'));P=a['P'];F0=a['F'];N=a['N'];UV=a['UV'];W,rep=repair(a);B=a['bind'];parents=a['parent'];names=a['joints'].tolist();M=a['morphP'];MN=a['morphN']
 if sel is None:F=F0;ids=np.arange(len(F0))
 else:
  r=np.load(sel);F=r['F'];ids=r['source_face_ids']
 # Stable original vertex first corner for eligible replacement. Existing corners use exact original UV and normals.
 first={}
 for fi,row in enumerate(F0):
  for k,v in enumerate(row):
   if int(v) not in first:first[int(v)]=(fi,k)
 raw=[];norm=[];tex=[];iout=[];srcid=[];mapping={};changed=0
 for fi,row in zip(ids,F):
  for k,v in enumerate(row):
   v=int(v);i,j=(fi,k)if F0[fi,k]==v else first[v];changed+=int(i!=fi or j!=k)
   n=N[i,j].astype('<f4');uv=UV[i,j].astype('<f4')
   key=(v,n.tobytes(),uv.tobytes())
   if key not in mapping: mapping[key]=len(raw);raw.append(P[v]);norm.append(n);tex.append(uv);srcid.append(v)
   iout.append(mapping[key])
 Pnew=np.asarray(raw,'<f4');Nnew=np.asarray(norm,'<f4');Unew=np.asarray(tex,'<f4');source_ids=np.asarray(srcid,'<u4');I=np.asarray(iout,'<u4').reshape(-1,3)
 J=np.zeros((len(srcid),4),'<u2');We=np.zeros((len(srcid),4),'<f4')
 for i,v in enumerate(srcid):
  z=np.where(W[v]>0)[0];z=z[np.argsort(-W[v,z],kind='stable')];J[i,:len(z)]=z;We[i,:len(z)]=W[v,z];We[i]/=We[i].sum()
 # GLB buffers. All values are retained source-indexed float32 arrays.
 doc={'asset':{'version':'2.0','generator':'Animake CC0 Siroino private native copy, original bind/index lineage'},'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'scenes':[],'scene':0,'skins':[],'animations':[],'materials':[],'images':[],'textures':[],'extensionsUsed':['KHR_texture_transform']}
 buf=bytearray()
 def view(data,target=None):
  b=bytes(data);buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(b);v={'buffer':0,'byteOffset':o,'byteLength':len(b)}
  if target:v['target']=target
  idx=len(doc['bufferViews']);doc['bufferViews'].append(v);return idx
 def acc(z,typ,tar=None,minmax=False,sparse=False):
  z=np.ascontiguousarray(z);width=z.shape[1]if z.ndim==2 else 1;count=len(z);ct={'<f4':5126,'<u4':5125,'<u2':5123,'|u1':5121}[z.dtype.str];x={'componentType':ct,'count':count,'type':typ}
  if sparse:
   idx=np.where(np.any(z!=0,axis=1))[0].astype('<u4')
   if len(idx) and len(idx)<count*.75:
    x['sparse']={'count':len(idx),'indices':{'bufferView':view(idx.tobytes()),'componentType':5125},'values':{'bufferView':view(z[idx].tobytes())}}
   else:x['bufferView']=view(z.tobytes(),tar)
  else:x['bufferView']=view(z.tobytes(),tar)
  if minmax:x.update({'min':z.reshape(count,width).min(0).astype(float).tolist(),'max':z.reshape(count,width).max(0).astype(float).tolist()})
  j=len(doc['accessors']);doc['accessors'].append(x);return j
 attr={'POSITION':acc(Pnew,'VEC3',34962,True),'NORMAL':acc(Nnew,'VEC3',34962)}
 for k in range(Unew.shape[1]):attr['TEXCOORD_'+str(k)]=acc(Unew[:,k,:],'VEC2',34962)
 attr['JOINTS_0']=acc(J,'VEC4',34962);attr['WEIGHTS_0']=acc(We,'VEC4',34962)
 # private provenance custom scalar attribute; ordinary glTF renderer need not use it.
 attr['_SOURCE_VERTEX_ID']=acc(source_ids,'SCALAR',34962)
 targets=[]
 for k in range(len(M)):
  d=M[k,source_ids].astype('<f4');dn=MN[k,source_ids].astype('<f4')
  targets.append({'POSITION':acc(d,'VEC3',34962,True,True),'NORMAL':acc(dn,'VEC3',34962,False,True)})
 pr={'attributes':attr,'indices':acc(I.ravel(),'SCALAR',34963),'material':0,'targets':targets}
 doc['meshes']=[{'name':name,'primitives':[pr],'weights':[0.]*len(targets),'extras':{'targetNames':a['morph_names'].tolist(),'source_uv_set_names':a['uv_names'].tolist()}}]
 T,q,S,G=trs(B,parents);roots=[];joints=[]
 for i,nm in enumerate(names):
  node={'name':nm,'translation':T[i].tolist(),'rotation':q[i].tolist(),'scale':S[i].tolist()}
  children=np.where(parents==i)[0]
  if len(children):node['children']=children.tolist()
  if parents[i]<0:roots.append(i)
  joints.append(i);doc['nodes'].append(node)
 assert len(roots)==1
 meshidx=len(doc['nodes']);doc['nodes'].append({'name':name,'mesh':0,'skin':0})
 IB=acc(np.linalg.inv(B).transpose(0,2,1).reshape(-1,16).astype('<f4'),'MAT4')
 doc['skins']=[{'name':'Source exact 60 native bind joints','joints':joints,'inverseBindMatrices':IB,'skeleton':roots[0]}];doc['scenes']=[{'nodes':roots+[meshidx]}]
 # All original 4 texcoord streams numerically source exact. Negative texture transform
 # reconciles source FBX bottom-left image sampling with glTF top-left convention.
 z=zipfile.ZipFile(ZIP)
 model='PC'if source=='PC'else'Mobail';nm='SiroinoSotaiNormal_PC_2k.png'if source=='PC'else'SiroinoSotaiNormal_Mobile_2k.png';tx=z.read(f'SiroinoSotai_1.0/TEX/{model}/{nm}')
 im=view(tx);doc['images']=[{'bufferView':im,'mimeType':'image/png','name':nm}];doc['textures']=[{'source':0}]
 mat=json.loads((D/(source+'-source-receipt.json')).read_text())['source_material'];col=mat['DiffuseColor']
 doc['materials']=[{'name':'Source diffuse + original normal texture (glTF material adaptation)','pbrMetallicRoughness':{'baseColorFactor':[*col,1],'metallicFactor':0,'roughnessFactor':.68},'normalTexture':{'index':0,'texCoord':0,'extensions':{'KHR_texture_transform':{'offset':[0,1],'scale':[1,-1]}}},'doubleSided':True}]
 # Actual ordinary native animation channels, existing source no animations. One authored
 # 0→pose→0 diagnostic per named joint and combined: local bend axes in source bind.
 poses={'Elbow_L_60':{'LowerArm_L':('z',-60)},'Knee_L_60':{'LowerLeg_L':('x',60)},'Finger_L_curl':{'IndexProximal_L':('x',-25),'IndexIntermediate_L':('x',-45),'IndexDistal_L':('x',-30)},'Combined_L':{'LowerArm_L':('z',-60),'LowerLeg_L':('x',60),'IndexProximal_L':('x',-25),'IndexIntermediate_L':('x',-45),'IndexDistal_L':('x',-30)}}
 ti=acc(np.asarray([0,1,2],'<f4'),'SCALAR',None,True)
 for nm,ps in poses.items():
  channels=[];samplers=[]
  for bone,(axis,angle)in ps.items():
   i=names.index(bone);rot=Rotation.from_quat(q[i])*Rotation.from_euler(axis,angle,degrees=True);vals=np.array([q[i],rot.as_quat(),q[i]],'<f4')
   si=acc(vals,'VEC4');k=len(channels);channels.append({'sampler':k,'target':{'node':i,'path':'rotation'}});samplers.append({'input':ti,'output':si,'interpolation':'LINEAR'})
  doc['animations'].append({'name':nm,'channels':channels,'samplers':samplers})
 doc['buffers']=[{'byteLength':len(buf)}]
 js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4));b=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf
 p=D/(name+'.glb');p.write_bytes(b)
 # Source index lineages for exact topology, native attributes and held poses.
 np.savez_compressed(D/(name+'-lineage.npz'),render_source_vertex=source_ids,physical_source_face=ids,physical_source_F=F,render_I=I)
 return {'name':name,'source':source,'T':len(F),'physical_used_vertices':len(np.unique(F)),'render_vertices':len(Pnew),'UV_sets':Unew.shape[1],'skin_joints':len(names),'source_morph_channels':len(targets),'normal_texture_sha256':hashlib.sha256(tx).hexdigest(),'same_original_face_corners':int(F.size-changed),'adopted_endpoint_corners':changed,'bone_world_TRS_max_delta':float(np.max(np.abs(B-G))),'original_source_skin_corrected_rows':rep,'GLB_sha256':sha(p),'lineage_sha256':sha(D/(name+'-lineage.npz'))}
def main():
 out=[]
 for name,src,sel in [('PC-original-copy','PC',None),('Mobile-original-copy','Mobile',None),('PC-13000','PC',D/'PC-13000-selection.npz'),('PC-12126','PC',D/'PC-11800-selection.npz')]:
  r=make(name,src,sel);out.append(r);print(r,flush=True)
 (D/'export-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
