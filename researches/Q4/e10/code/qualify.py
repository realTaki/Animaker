"""Source-only native CC0 Akane original v1.0 ear author serialized control mapping; only neutral/development CE03."""
from pathlib import Path
import sys,zipfile,tarfile,re,hashlib,json,collections,numpy as np
from scipy.spatial.transform import Rotation
import os
R=Path(os.environ['ANIMAKE_Q4E10_REPO']);S=Path(os.environ['ANIMAKE_Q4E10_SRC']);sys.path[:0]=[os.environ['ANIMAKE_Q4E10_DEPS'],str(R)]
from donor_probe import FBX,text,properties,mesh_data,components
D=Path(__file__).resolve().parent;Z=S/'private/akane_ver1.0.zip';sha=lambda b:hashlib.sha256(b).hexdigest()
def source():
 paths={};data={};meta={};fbs={}
 with zipfile.ZipFile(Z)as z:
  raw=z.read(next(n for n in z.namelist()if n.endswith('/PC_akane.fbx')))
  with z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as f,tarfile.open(fileobj=f,mode='r|gz')as t:
   for m in t:
    if not m.isfile():continue
    k,_,ext=m.name.partition('/')
    if ext=='pathname'and m.size<4096:paths[k]=t.extractfile(m).read().decode(errors='replace')
    if ext=='asset'and 0<m.size<10000000:
     q=t.extractfile(m).read()
     if q.startswith(b'Kaydara FBX Binary'):fbs[k]=sha(q)
     if q.startswith(b'%YAML')and b'AnimationClip:'in q:data[k]=q
    if ext=='asset.meta'and m.size<200000:
     q=t.extractfile(m).read()
     if b'ModelImporter:'in q:meta[k]=q
 pc=next(k for k,p in paths.items()if p.endswith('/PC_akane.fbx'));assert fbs[pc]==sha(raw)
 clips={p.split('/')[-1]:data[k]for k,p in paths.items()if '/animation/ear/'in p and p.endswith('.anim')and k in data}
 return raw,clips,sha(meta[pc])
def parse_rotation_clip(raw,position=False):
 s=raw.decode();begin=s.find('m_EulerCurves:');end=s.find('m_PositionCurves:');assert begin>=0 and end>begin
 txt=s[begin:end]
 # Actual source curve permanent single key at t0 for both named ear bones.
 blocks=txt.split('  - curve:')[1:];out={}
 for b in blocks:
  assert len(re.findall(r'\btime:',b))==1 and re.search(r'time: 0\b',b)and re.search(r'm_RotationOrder: 4',b)
  a=re.search(r'value: \{x: ([^,]+), y: ([^,]+), z: ([^}]+)\}',b);name=re.search(r'path: (.+)$',b,re.M)[1].strip().split('/')[-1];assert name in('dog_ear.L.001','dog_ear.R.001')
  out[name]=np.array([float(a[i])for i in range(1,4)])
 assert len(out)==2
 pos=s[end:s.find('m_ScaleCurves:')]
 if position:
  pp={}
  for b in pos.split('  - curve:')[1:]:
   a=re.search(r'value: \{x: ([^,]+), y: ([^,]+), z: ([^}]+)\}',b);name=re.search(r'path: (.+)$',b,re.M)[1].strip().split('/')[-1];pp[name]=np.array([float(a[i])for i in range(1,4)])
  return out,pp
 assert '  - curve:'not in pos,'rotation-only actual native source expected'
 return out
def rig(raw):
 g=mesh_data(raw);f=FBX(raw);objects={int(x.props[0]):x for x in f.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list);par=collections.defaultdict(list)
 for c in f.tree('Connections').kids:
  if c.name=='C'and len(c.props)>=3 and isinstance(c.props[1],int)and isinstance(c.props[2],int):
   a,b=c.props[1:3];ch[b].append(a);par[a].append(b)
 def child(i,kind,sub=None):return [objects[k]for k in ch[i]if k in objects and objects[k].name==kind and(sub is None or text(objects[k].props[2])==sub)]
 mid=next(i for i,x in objects.items()if x.name=='Model'and text(x.props[1])=='dog_ear')
 ge=child(mid,'Geometry','Mesh')[0];sk=child(ge.props[0],'Deformer','Skin')[0];cs=child(sk.props[0],'Deformer','Cluster')
 boneids=[child(c.props[0],'Model')[0].props[0]for c in cs];names=[text(objects[k].props[1])for k in boneids]
 B=np.array([c.value('TransformLink').reshape(4,4).T for c in cs]);pp=np.array([next((boneids.index(k)for k in par[j]if k in boneids),-1)for j in boneids]);L=np.stack([np.linalg.inv(B[p])@B[i]if p>=0 else B[i]for i,p in enumerate(pp)])
 ear=g['dog_ear'];W=np.zeros((len(ear['P']),len(names)))
 for i,c in enumerate(cs):
  ix,w=c.value('Indexes'),c.value('Weights')
  if ix is not None and w is not None:W[ix,i]=w
 assert np.isfinite(W).all()and (W.sum(1)>0).all()and W.min()>=-1e-4
 rawW=W.copy();W=np.maximum(0,W);W/=W.sum(1)[:,None]
 J=np.argsort(-W,axis=1,kind='stable')[:,:4];w=np.take_along_axis(W,J,axis=1);assert (W>0).sum(1).max()<=4
 return g,ear,names,B,pp,L,J,w,rawW,objects
REF=np.diag([-1.,1.,1.])
def unity_to_fbx(e):
 # Unity serialized local Euler uses Z-X-Y extrinsic, reflected X to actual native FBX local coordinate.
 u=Rotation.from_euler('zxy',np.asarray(e)[[2,0,1]],degrees=True).as_matrix();return REF@u@REF
def unscale(A):
 s=np.linalg.norm(A[:3,:3],axis=0);return A[:3,:3]/s,s
def pose(ear,names,B,pp,L,J,w,delta):
 LL=L.copy()
 for name,v in delta.items():
  i=names.index(name);F,sc=unscale(LL[i]);LL[i,:3,:3]=(F@v)*sc
 G={}
 def place(i):
  if i not in G:G[i]=place(int(pp[i]))@LL[i]if pp[i]>=0 else LL[i]
  return G[i]
 M=np.stack([place(i)for i in range(len(B))])@np.linalg.inv(B)
 P=ear['P'];hp=np.c_[P,np.ones(len(P))];q=np.einsum('nkij,nj->nki',M[J],hp)[:,:,:3];p=np.einsum('nk,nki->ni',w,q);return p,M
if __name__=='__main__':
 raw,clips,meta=source();g,ear,names,B,pp,L,J,w,rawW,objects=rig(raw)
 neutral,trans=parse_rotation_clip(clips['CE_00.anim'],True);dev=parse_rotation_clip(clips['CE03_wink.anim'])
 compare={};deltas={}
 for nm,e in neutral.items():
  i=names.index(nm);F,scale=unscale(L[i]);G=unity_to_fbx(e);a=float(np.degrees(Rotation.from_matrix(F.T@G).magnitude()));tr=L[i,:3,3];u=REF@trans[nm];factor=float((tr@u)/(tr@tr));res=float(np.linalg.norm(factor*tr-u)*1000)
  deltas[nm]=G.T@unity_to_fbx(dev[nm])
  compare[nm]={'nativeBindLocalEulerXYZDegrees':Rotation.from_matrix(F).as_euler('xyz',degrees=True).tolist(),'sourceNeutralActualUnityEulerXYZ':e.tolist(),'actualReflectedZXYAngularResidualDeg':a,'actualNativeBindLocalTranslation':tr.tolist(),'actualSourceNeutralUnityTranslation':trans[nm].tolist(),'observedUniformUnityToNativeTranslationRatio':factor,'translationFitResidualMM':res,'sourceDevActualAuthoredUnityEulerXYZ':dev[nm].tolist(),'actualDevelopmentRelativeRotationDeg':float(np.degrees(Rotation.from_matrix(deltas[nm]).magnitude()))}
 p0,M0=pose(ear,names,B,pp,L,J,w,{})
 p,M=pose(ear,names,B,pp,L,J,w,deltas);E=np.linalg.norm(p-ear['P'],axis=1)*1000
 rec={'actualOriginalArchiveSHA':sha(Z.read_bytes()),'actualOriginalPCSourceFBXSHA':sha(raw),'actualEmbeddedUnityFBXExact':True,'actualImporterMetaSHA':meta,'actualSourceNeutralClipSHA':sha(clips['CE_00.anim']),'actualDevelopmentAuthorClipSHA':sha(clips['CE03_wink.anim']),'actualNativeEarV':len(ear['P']),'actualNativeEarT':len(ear['T']),'actualNativeRigBones':len(names),'actualActiveNativeWeightBones':[names[i]for i in np.unique(J[w>0])],'actualSourceRawWeightNegativeRows':int((rawW<0).any(1).sum()),'actualSourceRawWeightSumResidualMax':float(np.max(abs(rawW.sum(1)-1))),'sourceNeutralMappingCompare':compare,'actualNativeRestLBSMaxMM':float(np.linalg.norm(p0-ear['P'],axis=1).max()*1000),'developmentPoseActualSourceNativeMovedV':int((E>.0001).sum()),'developmentPoseActualSourceRMSMM':float(np.sqrt(np.mean(E*E))),'developmentPoseActualSourceMaxMM':float(E.max()),'actualNativeClipInventory':{k:{'bytes':len(q),'SHA':sha(q),'rotationOnly':not bool(re.search(r'  m_PositionCurves:\n  -',q.decode()))}for k,q in clips.items()},'scope':'Actual original author Unity serialized single-key ear transforms, source neutral ZXY reflection mapped and native rest-relative direct LBS diagnosed only on CE03 developer state; no Unity PhysBone/runtime, no evaluation target pose rendered/fitted, translation-only clip interpretation not assumed.'}
 (D/'source-rig-qualification.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2));print('SHA',sha((D/'source-rig-qualification.json').read_bytes()))
