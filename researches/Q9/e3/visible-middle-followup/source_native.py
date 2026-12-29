"""Private actual source probe/adapter, preserve real source P/I/UV/skin on original native garments."""
import sys,json,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
CANON=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
DONOR=Path('${ANIMAKE_CC0_SOURCE_ROOT}')
POSES={'Bend60':{'LowerArm_L':('z',-60)},'Bend90':{'LowerArm_L':('z',-90)},'RaiseFlex':{'UpperArm_L':('z',-25),'LowerArm_L':('z',-60)}}
NAMES=['SiroinoSotai_PC','C_armcover','C_inner','C_jacket']
def read(donor=DONOR):
 sys.path.insert(0,str(donor))
 from donor_probe import patch_assets,mesh_data,components
 from inspect_fbx import FBX,text
 raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
 data=mesh_data(raw);f=FBX(raw);o={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list);par=collections.defaultdict(list)
 for c in f.tree('Connections').kids:
  if c.name=='C' and len(c.props)>=3 and isinstance(c.props[1],int) and isinstance(c.props[2],int):u,v=c.props[1:3];ch[v].append(u);par[u].append(v)
 child=lambda i,kind,sub=None:[o[k]for k in ch[i]if k in o and o[k].name==kind and (sub is None or text(o[k].props[2])==sub)]
 out={};rig=None;stats={}
 for n in NAMES:
  g=data[n];mid=next(i for i,m in o.items()if m.name=='Model'and text(m.props[1])==n);geo=child(mid,'Geometry','Mesh')[0];sk=child(geo.props[0],'Deformer','Skin')[0];cs=child(sk.props[0],'Deformer','Cluster')
  boneids=[child(c.props[0],'Model')[0].props[0]for c in cs];bones=np.array([text(o[j].props[1])for j in boneids]);bind=np.array([c.value('TransformLink').reshape(4,4).T for c in cs]);parent=np.array([next((boneids.index(k)for k in par[j]if k in boneids),-1)for j in boneids])
  if rig is None:rig=(bones,bind,parent)
  else:assert all(np.array_equal(p,q)for p,q in zip(rig,(bones,bind,parent))),n
  W=np.zeros((len(g['P']),len(bones)))
  for j,c in enumerate(cs):
   i,v=c.value('Indexes'),c.value('Weights')
   if i is not None and v is not None:W[i,j]=v
  assert np.isfinite(W).all()and(W.sum(1)>0).all()and(W>0).sum(1).max()<=8
  rawW=W.copy();W=np.maximum(W,0);W/=W.sum(1,keepdims=True);m=int((W>0).sum(1).max());width=4 if m<=4 else 8;J=np.argsort(-W,axis=1,kind='stable')[:,:width].astype('u2');ww=np.take_along_axis(W,J,axis=1)
  uv=[];names=[]
  for u in geo.kids:
   if u.name!='LayerElementUV':continue
   assert text(u.value('MappingInformationType'))=='ByPolygonVertex'and text(u.value('ReferenceInformationType'))=='IndexToDirect'
   P=u.value('UV').reshape(-1,2)[u.value('UVIndex')];st=np.r_[0,np.cumsum([len(q)for q in g['F']])[:-1]]
   uv.append(np.array([[P[o],P[o+j],P[o+j+1]]for q,o in zip(g['F'],st)for j in range(1,len(q)-1)]));names.append(text(u.value('Name')))
  uv=np.stack(uv,axis=2)
  # Exact source +X sleeve selected (one of two independent physical components).
  if n=='C_armcover':
   c=components(g['P'],g['F'])[0];ids=c['rawVIndices'];ti=np.flatnonzero(np.isin(g['T'],ids).all(1));assert len(ti)==1824
  else:ids=np.arange(len(g['P']));ti=np.arange(len(g['T']))
  F=np.searchsorted(ids,g['T'][ti]);P=g['P'][ids];N=g['TN'][ti];assert np.isfinite(N).all()
  out[n]={'P':P,'F':F,'J':J[ids],'W':ww[ids],'UV':uv[ti],'N':N,'ids':ids,'source_tri_ids':ti}
  wr=rawW[ids];wn=W[ids];stats[n]={'V':len(P),'T':len(F),'UVsets':len(names),'negative_skin_weight':{'rows':int((wr<0).any(1).sum()),'max_abs':float(max(0,-wr.min()))},'original_weight_sum_max_error':float(np.max(np.abs(wr.sum(1)-1))),'original_max_positive_influences':int((wr>0).sum(1).max()),'max_positive_normalized_vs_raw_L1':float(np.max(np.abs(wn-wr).sum(1)))}
 return out,rig,stats,data
def skin_matrices(rig,adjustments=None):
 from functools import lru_cache
 names,bind,parent=rig;L=[]
 for i,b in enumerate(bind):
  m=np.linalg.inv(bind[parent[i]])@b if parent[i]>=0 else b.copy()
  t=m[:3,3];s=np.linalg.norm(m[:3,:3],axis=0);q=Rotation.from_matrix(m[:3,:3]/s)
  if adjustments and names[i]in adjustments:
   axis,deg=adjustments[names[i]];q=q*Rotation.from_euler(axis,deg,degrees=True)
  X=np.eye(4);X[:3,:3]=q.as_matrix()*s;X[:3,3]=t;L.append(X)
 @lru_cache(None)
 def world(i):return world(int(parent[i]))@L[i]if parent[i]>=0 else L[i]
 return np.array([world(i)for i in range(len(bind))])@np.linalg.inv(bind)
def deform(g,M,P=None):
 a=g['P']if P is None else P
 m=np.einsum('vj,vjab->vab',g['W'],M[g['J']]);return np.einsum('vab,vb->va',m[:,:3,:3],a)+m[:,:3,3]
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--canonical',type=Path,default=CANON);ap.add_argument('--donor',type=Path,default=DONOR);args=ap.parse_args()
 sys.path.insert(0,str(args.canonical/'base/qa'))
 from strict_crossing_gate import exact,cross_exact
 out,rig,stats,data=read(args.donor);g=out['C_armcover'];srcgrid=np.load(D/'private-patch-grid.npz');grid=np.searchsorted(g['ids'],srcgrid['grid']);fmap=np.repeat(np.arange(len(data['C_armcover']['F'])),[len(q)-2 for q in data['C_armcover']['F']]);selected=np.isin(fmap[g['source_tri_ids']],srcgrid['source_faces']);assert selected.sum()==448
 # True source rest and actual existing joint diagnostic poses (no candidate).
 result={'source_native_meshes':stats,'source_native_rig_joints':len(rig[0]),'scope':'Actual original right sleeve, body and overlapping adjacent source cloth. No author action provided; diagnostic native skeletal transformations, not motion capture. Source physical counts scoped to selected patch.'}
 for name,change in [('rest',{}),*POSES.items()]:
  M=skin_matrices(rig,change);ps={n:deform(v,M)for n,v in out.items()}
  inside=exact(ps['C_armcover'],g['F'],selected);q={'self_pairs':len(inside),'body_pairs':len(cross_exact(ps['C_armcover'],g['F'],ps['SiroinoSotai_PC'],out['SiroinoSotai_PC']['F'],selected_a=selected)),'neighbor_pairs':{}}
  for n in ('C_inner','C_jacket'):q['neighbor_pairs'][n]=len(cross_exact(ps['C_armcover'],g['F'],ps[n],out[n]['F'],selected_a=selected))
  q['moved_sleeve_max_mm']=float(np.max(np.linalg.norm(ps['C_armcover']-g['P'],axis=1))*1000)
  print(name,q,flush=True);result[name]=q
 (D/'native-source-qualification.json').write_text(json.dumps(result,indent=2)+'\n')
