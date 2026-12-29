"""Native GLB export of observed reconstructed surfaces, known shared bind rig and cuff only.
Truth fixture export is evaluator-only, separate --truth path after candidate freeze.
"""
import sys,struct,json,hashlib,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def trs(B,par):
 T=[];Q=[];S=[];L=[]
 for i,b in enumerate(B):
  x=np.linalg.inv(B[par[i]])@b if par[i]>=0 else b
  t=x[:3,3];s=np.linalg.norm(x[:3,:3],axis=0);q=Rotation.from_matrix(x[:3,:3]/s);T.append(t);Q.append(q.as_quat());S.append(s);y=np.eye(4);y[:3,:3]=q.as_matrix()*s;y[:3,3]=t;L.append(y)
 G={}
 def place(i):
  if i not in G:G[i]=place(int(par[i]))@L[i]if par[i]>=0 else L[i]
  return G[i]
 return np.array(T),np.array(Q),np.array(S),np.array([place(i)for i in range(len(B))])
def poses():
 return {'Elbow60':{'LowerArm_L':('z',-60)},'Elbow90':{'LowerArm_L':('z',-90)}}
def export(name,P,F,W,cuff,cuffmap,rig):
 B=rig['bind'];par=rig['parent'];names=rig['joints'].tolist();T,Q,S,G=trs(B,par);P0=(P+rig['origin']).astype('<f4');I=F.astype('<u4')
 # native geometric normal, generic 2D coordinates (not source UV).
 x=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);N=np.zeros_like(P)
 for k in range(3):np.add.at(N,F[:,k],x)
 N=(N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)).astype('<f4');UV=np.c_[(P[:,0]+.01)/.15,(P[:,2]+.05)/.10].astype('<f4')
 J=np.argsort(-W,axis=1,kind='stable')[:,:4].astype('<u2');We=np.take_along_axis(W,J,axis=1).astype('<f4');We/=We.sum(1,keepdims=True)
 assert np.isfinite(N).all() and np.isfinite(We).all() and np.min(We)>=0
 doc={'asset':{'version':'2.0','generator':'Animake observation-only elbow sculpt and retopology study'},'bufferViews':[],'accessors':[],'nodes':[],'meshes':[],'scenes':[],'scene':0,'skins':[],'animations':[],'materials':[{'name':'Neutral clay diagnostic','pbrMetallicRoughness':{'baseColorFactor':[.72,.68,.64,1],'metallicFactor':0,'roughnessFactor':.75}}]}
 buf=bytearray()
 def acc(z,typ,tar=None,mm=False):
  z=np.ascontiguousarray(z);buf.extend(b'\0'*((-len(buf))%4));o=len(buf);buf.extend(z.tobytes());x={'buffer':0,'byteOffset':o,'byteLength':z.nbytes}
  if tar:x['target']=tar
  vi=len(doc['bufferViews']);doc['bufferViews'].append(x);d={'bufferView':vi,'componentType':{'<f4':5126,'<u4':5125,'<u2':5123}[z.dtype.str],'count':len(z),'type':typ}
  if mm:d['min']=z.reshape(len(z),-1).min(0).astype(float).tolist();d['max']=z.reshape(len(z),-1).max(0).astype(float).tolist()
  k=len(doc['accessors']);doc['accessors'].append(d);return k
 attr={'POSITION':acc(P0,'VEC3',34962,True),'NORMAL':acc(N,'VEC3',34962),'TEXCOORD_0':acc(UV,'VEC2',34962),'JOINTS_0':acc(J,'VEC4',34962),'WEIGHTS_0':acc(We,'VEC4',34962)}
 doc['meshes']=[{'name':name,'primitives':[{'attributes':attr,'indices':acc(I.ravel(),'SCALAR',34963),'material':0}]}]
 roots=[]
 for i,nm in enumerate(names):
  n={'name':nm,'translation':T[i].tolist(),'rotation':Q[i].tolist(),'scale':S[i].tolist()};ch=np.where(par==i)[0]
  if len(ch):n['children']=ch.tolist()
  if par[i]<0:roots.append(i)
  doc['nodes'].append(n)
 assert len(roots)==1
 doc['nodes'].append({'name':name,'mesh':0,'skin':0});ib=acc(np.linalg.inv(B).transpose(0,2,1).reshape(-1,16).astype('<f4'),'MAT4')
 doc['skins']=[{'name':'Known shared actual native source joint interface','joints':list(range(len(names))),'inverseBindMatrices':ib,'skeleton':roots[0]}];doc['scenes']=[{'nodes':roots+[len(names)]}]
 ti=acc(np.array([0,1,2],'<f4'),'SCALAR',None,True)
 for nm,ps in poses().items():
  chans=[];samps=[]
  for joint,(axis,ang)in ps.items():
   j=names.index(joint);v=Rotation.from_quat(Q[j])*Rotation.from_euler(axis,ang,degrees=True);a=acc(np.array([Q[j],v.as_quat(),Q[j]],'<f4'),'VEC4');k=len(chans);chans.append({'sampler':k,'target':{'node':j,'path':'rotation'}});samps.append({'input':ti,'output':a,'interpolation':'LINEAR'})
  doc['animations'].append({'name':nm,'channels':chans,'samplers':samps})
 doc['buffers']=[{'byteLength':len(buf)}];js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
 b=struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf;path=D/(name+'.glb');path.write_bytes(b)
 return {'name':name,'GLB_sha256':sha(path),'T':len(F),'V':len(P),'native_clips':list(poses()),'rig_joints':len(names),'max_bind_TRS_residual':float(np.max(np.abs(B-G))),'max_weight_row_error':float(np.max(np.abs(We.sum(1)-1))),'cuff':cuff.tolist(),'obs_cuff_ids':cuffmap.tolist(),'max_lost_weight_top4':float(np.max(W.sum(1)-np.take_along_axis(W,J,axis=1).sum(1))),'no_source_UV_or_morph':True}
def main():
 rig=dict(np.load(D/'observation/rig-only.npz'));out=[]
 if '--truth' in sys.argv:
  a=np.load(D/'eval-private/source.npz');cu=np.r_[a['cuff0'],a['cuff1']];r=export('truth',a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig);save(D/'eval-private/truth-export.json',r);print(r['GLB_sha256']);return
 for name in ('A','B','B-dense'):
  a=np.load(D/('B-dense.npz' if name=='B-dense'else name+'-geometry.npz'));cu=np.r_[a['cuff0'],a['cuff1']];oo=np.r_[a['order0'],a['order1']+len(a['cuff0'])];r=export(name,a['P'],a['F'],a['W'],cu,oo,rig);out.append(r);print(name,r['GLB_sha256'],r['T'],r['max_lost_weight_top4'])
 save(D/'export-receipt.json',out)
if __name__=='__main__':main()
