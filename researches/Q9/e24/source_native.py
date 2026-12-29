"""Read actual lawful native Sick skirt/body and use genuine measured source rig. No fitting or candidates."""
import sys,collections,hashlib,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
DONOR=Path('${ANIMAKE_CC0_SOURCE_ROOT}')
CANON=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
NAMES={'Cloth.fbx':('Skirt','Panties','Cloth','Socks'),'Sick.fbx':('SiroinoSotai_PC',)}
SOURCES={'Cloth.fbx':'1f52fd73fc994c29ad33bc41f0a7333b480ceb16fcdf313d4a98649e0ee75c79','Sick.fbx':'320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(donor=DONOR):
 sys.path.insert(0,str(donor))
 from source_census import nested_fbx
 from donor_probe import mesh_data,components
 from inspect_fbx import FBX,text
 raw=nested_fbx('Sick_v1.1.zip')
 out={};stats={};rig={};source_info={}
 for n,names in NAMES.items():
  assert sha(raw[n])==SOURCES[n];f=FBX(raw[n]);data=mesh_data(raw[n]);o={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list);par=collections.defaultdict(list)
  source_info[n]={'native_animation_stacks':sum(x.name=='AnimationStack' for x in o.values()),'models':len(data)}
  for c in f.tree('Connections').kids:
   if c.name=='C' and len(c.props)>=3 and isinstance(c.props[1],int) and isinstance(c.props[2],int):u,v=c.props[1:3];ch[v].append(u);par[u].append(v)
  child=lambda i,kind,sub=None:[o[k]for k in ch[i]if k in o and o[k].name==kind and (sub is None or text(o[k].props[2])==sub)]
  for k in names:
   g=data[k];mid=next(i for i,m in o.items()if m.name=='Model'and text(m.props[1])==k);geo=child(mid,'Geometry','Mesh')[0];sk=child(geo.props[0],'Deformer','Skin')[0];cs=child(sk.props[0],'Deformer','Cluster');boneids=[child(c.props[0],'Model')[0].props[0]for c in cs];bones=[text(o[j].props[1])for j in boneids];bind=np.array([c.value('TransformLink').reshape(4,4).T for c in cs]);parent=np.array([next((boneids.index(l)for l in par[j]if l in boneids),-1)for j in boneids]);W=np.zeros((len(g['P']),len(bones)))
   for j,b in enumerate(bones):
    p=bones[parent[j]] if parent[j]>=0 else None
    if b in rig:
     assert rig[b][0]==p,(b,rig[b][0],p)
     assert np.max(np.abs(rig[b][1]-bind[j]))<1e-6,(b,np.max(np.abs(rig[b][1]-bind[j])))
    else:rig[b]=(p,bind[j])
   for j,c in enumerate(cs):
    i,v=c.value('Indexes'),c.value('Weights')
    if i is not None and v is not None:W[i,j]=v
   ids=np.unique(g['T']);wr=W[ids];w=np.maximum(wr,0);w/=w.sum(1)[:,None];width=4 if (w>0).sum(1).max()<=4 else 8;J=np.argsort(-w,axis=1,kind='stable')[:,:width].astype('u2');ww=np.take_along_axis(w,J,axis=1)
   # Native corner UV and normal exact float32 export. Use all active source faces and vertices.
   uv=[]
   for u in geo.kids:
    if u.name!='LayerElementUV':continue
    assert text(u.value('MappingInformationType'))=='ByPolygonVertex'
    Q=u.value('UV').reshape(-1,2);ix=u.value('UVIndex')
    if ix is not None:Q=Q[ix]
    st=np.r_[0,np.cumsum([len(q)for q in g['F']])[:-1]]
    uv.append(np.array([[Q[o],Q[o+j],Q[o+j+1]]for q,o in zip(g['F'],st)for j in range(1,len(q)-1)]))
   F=np.searchsorted(ids,g['T']);out[k]={'P':g['P'][ids],'F':F,'UV':np.stack(uv,axis=2),'N':g['TN'],'J':J,'W':ww,'bones':bones,'ids':ids,'Fpoly':[np.searchsorted(ids,q) for q in g['F']]}
   s=np.sort(w,axis=1)[:,::-1];stats[k]={'V':len(ids),'T':len(F),'raw_unused':len(g['P'])-len(ids),'UVsets':len(uv),'native_skinned_bones':len(bones),'negative_rows':int((wr<0).any(1).sum()),'raw_sum_min_max':[float(wr.sum(1).min()),float(wr.sum(1).max())],'max_positive':int((wr>0).sum(1).max()),'fifth_and_later_mass_max':float(s[:,4:].sum(1).max()),'shape_names':list(g['shapes'])}
 names=np.array(list(rig));bind=np.array([rig[b][1] for b in names]);parent=np.array([list(names).index(rig[b][0]) if rig[b][0] else -1 for b in names]);assert (parent<0).sum()==1
 for k,g in out.items():
  remap=np.array([list(names).index(b)for b in g.pop('bones')]);g['J']=remap[g['J']].astype('u2')
 return out,(names,bind,parent),stats,source_info
if __name__=='__main__':
 from scipy.spatial.transform import Rotation
 sys.path.insert(0,str(CANON/'base/qa'))
 sys.path.insert(0,'${ANIMAKE_PRIOR_SLEEVE_STUDY}')
 import importlib.util
 spec=importlib.util.spec_from_file_location('prior_native','${ANIMAKE_PRIOR_SLEEVE_STUDY}/source_native.py');pre=importlib.util.module_from_spec(spec);spec.loader.exec_module(pre)
 from strict_crossing_gate import exact,cross_exact
 o,rig,stats,info=read();print('common rig',len(rig[0]),{k:{j:v for j,v in q.items() if j!='shape_names'}for k,q in stats.items()},info,flush=True)
 for k,g in o.items():print(k,'bounds',g['P'].min(0),g['P'].max(0),flush=True)
 # Qualification development-only poses; no held poses read/rendered.
 poses={'rest':{},'dev_left_forward':{'UpperLeg_L':('x',25)},'dev_open':{'UpperLeg_L':('z',15),'UpperLeg_R':('z',-15)}}
 records={}
 for k,change in poses.items():
  M=pre.skin_matrices(rig,change);pp={n:pre.deform(g,M)for n,g in o.items()};g=o['Skirt'];P=pp['Skirt'];sel=np.ones(len(g['F']),bool);q={'self':len(exact(P,g['F'],sel)),'cross':{},'max_displacement_mm':float(np.linalg.norm(P-g['P'],axis=1).max()*1000)}
  for n in o:
   if n=='Skirt':continue
   f=o[n]['F'];p=pp[n];lo=P.min(0);hi=P.max(0);a=p[f];ok=((a.max(1)>=lo)&(a.min(1)<=hi)).all(1)
   q['cross'][n]=len(cross_exact(P,g['F'],p,f,selected_b=ok))if ok.any()else 0
  print(k,q,flush=True);records[k]=q
 (D/'native-rig-qualification.json').write_text(json.dumps({'source_archive_sha256':'6748f6429066febdb889021279dd23df7208e83c905dc027c4d9fb43fc28fab8','native_fbx_sha256':SOURCES,'rig_joint_count':int(len(rig[0])),'source_files':info,'source':stats,'development_only_pose_source_contacts':records},indent=2)+'\n')
 np.savez_compressed(D/'private-native-source.npz',bones=rig[0],bind=rig[1],parent=rig[2],**{n+'_'+k:g[k]for n,g in o.items()for k in ('P','F','UV','N','J','W','ids')})
