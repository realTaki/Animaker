"""Private actual PC Akane 1.1; output candidate inputs separately from evaluator-only source keys."""
import argparse,sys,hashlib,collections,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
SHA='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
PATCH='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36'
AXES=['Chest_L','Spine_L']
def dump(p,a):Path(p).write_text(json.dumps(a,indent=2,allow_nan=False)+'\n')
def load(donor_dir,truth=False):
 sys.path.insert(0,str(donor_dir))
 from donor_probe import patch_assets,mesh_data,components
 from inspect_fbx import FBX,text,properties
 assert hashlib.sha256((donor_dir/'private/Akane_1.1_patch.zip').read_bytes()).hexdigest()==PATCH
 pack,_=patch_assets(); raw=pack['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()==SHA
 d=mesh_data(raw);f=FBX(raw);o={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 ch=collections.defaultdict(list);par=collections.defaultdict(list)
 for c in f.tree('Connections').kids:
  if c.name=='C' and len(c.props)>=3 and isinstance(c.props[1],int) and isinstance(c.props[2],int):
   a,b=c.props[1:3];ch[b].append(a);par[a].append(b)
 def choose(n):return next(i for i,m in o.items()if m.name=='Model' and text(m.props[1])==n)
 def child(i,kind,sub=None):return [o[k]for k in ch[i] if k in o and o[k].name==kind and (sub is None or text(o[k].props[2])==sub)]
 def extract(n,torso):
  g=d[n];mid=choose(n);geo=child(mid,'Geometry','Mesh')[0]
  sk=child(geo.props[0],'Deformer','Skin')[0];cs=child(sk.props[0],'Deformer','Cluster')
  boneids=[child(c.props[0],'Model')[0].props[0]for c in cs]
  bones=[text(o[k].props[1])for k in boneids]
  bind=np.array([c.value('TransformLink').reshape(4,4).T for c in cs]);x=np.array([c.value('Transform').reshape(4,4).T for c in cs]);assert np.max(np.abs(bind@x-(bind@x)[0]))<1e-6
  parent=np.array([next((boneids.index(k)for k in par[j] if k in boneids),-1)for j in boneids])
  W=np.zeros((len(g['P']),len(bones)))
  for i,c in enumerate(cs):
   ix,w=c.value('Indexes'),c.value('Weights')
   if ix is None or w is None:continue
   W[ix,i]=w
  assert np.isfinite(W).all() and (W.sum(1)>0).all() and (W>0).sum(1).max()<=4, (n,np.isfinite(W).all(),W.min(),W.sum(1).min(),(W>0).sum(1).max())
  # Preserve source positive proportions, normalize only native input tiny residual for glTF.
  wh=W.sum(1);negative={'rows':int((W<0).any(1).sum()),'max_abs':float(max(0,-W.min()))};assert negative['max_abs']<1e-4
  W=np.maximum(W,0);W/=W.sum(1)[:,None]
  J=np.argsort(-W,axis=1,kind='stable')[:,:4].astype(np.uint16);w=np.take_along_axis(W,J,axis=1)
  UV=[];uvnames=[]
  for l in geo.kids:
   if l.name!='LayerElementUV':continue
   assert text(l.value('MappingInformationType'))=='ByPolygonVertex' and text(l.value('ReferenceInformationType'))=='IndexToDirect'
   u=l.value('UV').reshape(-1,2)[l.value('UVIndex')];starts=np.r_[0,np.cumsum([len(q)for q in g['F']])[:-1]]
   UV.append(np.array([[u[o],u[o+j],u[o+j+1]]for q,o in zip(g['F'],starts) for j in range(1,len(q)-1)]));uvnames.append(text(l.value('Name')))
  UV=np.stack(UV,axis=2)
  if torso:
   cc=components(g['P'],g['F']);c=cc[0];ids=c['rawVIndices'];tt=np.flatnonzero(np.isin(g['T'],ids).all(1));assert len(tt)==3506 and len(ids)==1814
  else: ids=np.arange(len(g['P']));tt=np.arange(len(g['T']))
  F=np.searchsorted(ids,g['T'][tt]);N=g['TN'][tt];assert np.isfinite(N).all()
  P=g['P'][ids]; keys=np.array([g['shapes'][k][ids]for k in AXES]) if (not torso or truth) else None
  arrays={'P':P,'F':F,'UV':UV[tt],'N':N,'J':J[ids],'W':w[ids],'ids':ids,'uvnames':np.array(uvnames),'native_weight_sum_max_error':float(np.max(np.abs(wh-1))),'native_negative_rows':negative['rows'],'native_negative_max_abs':negative['max_abs']}
  if keys is not None: arrays['keys']=keys
  return arrays,(np.array(bones),bind,parent)
 B,r=extract('SiroinoSotai_PC',False);G,s=extract('C_inner',True)
 assert all(np.array_equal(x,y)for x,y in zip(r,s)), 'body garment rig differs'
 assert len(B['P'])==8435 and len(B['F'])==16732
 return B,G,r
def main():
 a=argparse.ArgumentParser();a.add_argument('donor',type=Path);a.add_argument('--truth',action='store_true');a=a.parse_args()
 B,G,r=load(a.donor,a.truth)
 if a.truth:
  # The actual author garment delta array stored only after A/B output seal.
  np.savez_compressed(D/'private/source-garment-keys.npz',keys=G['keys'])
 else:
  out={}
  for p,z in [('body',B),('garment',G)]:
   for k,v in z.items():out[p+'_'+k]=v
  out.update(bones=r[0],bind=r[1],parent=r[2]);assert 'garment_keys' not in out
  np.savez_compressed(D/'private/fit-input.npz',**out)
  dump(D/'source-qualification.json',{'source_sha256':SHA,'source_patch_sha256':PATCH,'source':'https://booth.pm/ja/items/8861598','creator':'minto_akayama / 山野重工赤山派閥独立支部','scope':'CC0 original native data only; no original data distribution','body_V':len(B['P']),'body_T':len(B['F']),'garment_V':len(G['P']),'garment_T':len(G['F']),'native_rig_joints':len(r[0]),'uv_sets':[len(B['uvnames']),len(G['uvnames'])],'native_weight_sum_max_error':[B['native_weight_sum_max_error'],G['native_weight_sum_max_error']],'fit_input_sha256':hashlib.sha256((D/'private/fit-input.npz').read_bytes()).hexdigest(),'native_negative_weight_rows':[B['native_negative_rows'],G['native_negative_rows']],'native_negative_max_abs':[B['native_negative_max_abs'],G['native_negative_max_abs']],'candidate_garment_keys_present':False})
if __name__=='__main__':main()
