"""Source-neutral qualification of original Sick creator prefab actual eye descriptor and native FBX rig. No selected Up/Down quaternion or morph delta values accessed."""
from pathlib import Path
import sys,zipfile,tarfile,re,hashlib,json,collections,struct,numpy as np
from scipy.spatial.transform import Rotation
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');S=Path('${ANIMAKE_AUTHORIZED_NATIVE_SOURCE_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import FBX,text,properties,polies,components
D=Path(__file__).resolve().parent;Z=S/'private/Sick_v1.1.zip';sha=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(Z)as z:
 raw=z.read(next(n for n in z.namelist()if n.endswith('/Sick.fbx')));paths={};assets={};metas={};fbsha={}
 with z.open(next(n for n in z.namelist()if n.endswith('.unitypackage')))as ff,tarfile.open(fileobj=ff,mode='r|gz')as t:
  for m in t:
   if not m.isfile():continue
   k,_,ext=m.name.partition('/')
   if ext=='pathname'and m.size<4096:paths[k]=t.extractfile(m).read().decode(errors='replace')
   if ext=='asset':
    if 0<m.size<20000000:
     a=t.extractfile(m).read()
     if a.startswith(b'Kaydara FBX Binary'):fbsha[k]=sha(a)
     if a.startswith(b'%YAML')and b'customEyeLookSettings'in a:assets[k]=a
   if ext=='asset.meta'and m.size<200000:
    x=t.extractfile(m).read()
    if b'ModelImporter:'in x:metas[k]=x
 prefab_id=next(k for k,p in paths.items()if p=='Assets/Sick/Sick.prefab');pf=assets[prefab_id];s=pf.decode()
 fbx_id=next(k for k,p in paths.items()if p.endswith('/Sick.fbx'));assert fbsha[fbx_id]==sha(raw)
 importer=metas[fbx_id];guid=re.search(rb'\bguid: ([0-9a-f]+)',importer)[1].decode()
 def doc(i):return re.search(r'^--- !u!\d+ &'+str(i)+r'[^\n]*(?:\n(?!--- ).*)*',s,re.M)[0]
 def objname(t):
  ix=re.search(r'm_GameObject: \{fileID: (-?\d+)\}',t)[1];return re.search(r'm_Name: (.+)',doc(ix))[1].strip()
 i=s.index('customEyeLookSettings');ss=s[i:i+4000];straight=ss[:ss.index('    eyesLookingUp:')]
 # Neutral source straight quaternions only. Selected authored Up/Down rotations values do not parse.
 def quat(t):return np.array([float(re.search(r'\b'+k+r': ([^,}]+)',t)[1])for k in ('x','y','z','w')])
 def xyz(t):return np.array([float(re.search(r'\b'+k+r': ([^,}]+)',t)[1])for k in ('x','y','z')])
 source={}
 for side,lab in (('leftEye','left'),('rightEye','right')):
  ix=re.search(side+r': \{fileID: (-?\d+)\}',straight)[1];v=doc(ix);father=doc(re.search(r'm_Father: \{fileID: (-?\d+)\}',v)[1]);name=objname(v);par=objname(father);nr=quat(re.search(r'm_LocalRotation: (\{[^}]+\})',v)[1]);np0=xyz(re.search(r'm_LocalPosition: (\{[^}]+\})',v)[1]);st=quat(re.search(r'\b'+lab+r': (\{[^}]+\})',straight)[1]);source[name]={'sourcePrefabTransformID':ix,'actualSourceParent':par,'actualSourceNeutralLocalRotationXYZW':nr.tolist(),'actualSourceNeutralLocalTranslation':np0.tolist(),'actualDescriptorNeutralStraightXYZW':st.tolist()}
 rid=re.search(r'eyelidsSkinnedMesh: \{fileID: (-?\d+)\}',ss)[1];rd=doc(rid);meshguid=re.search(r'm_Mesh: \{[^}]*guid: ([0-9a-f]+)',rd)[1];assert meshguid==guid
 idx=list(struct.unpack('<iii',bytes.fromhex(re.search(r'eyelidsBlendshapes: ([0-9a-f]+)',ss)[1])));assert idx==[-1,17,18]
fb=FBX(raw);objs={x.props[0]:x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)};ch=collections.defaultdict(list);out=collections.defaultdict(list)
for n in fb.tree('Connections').kids:
 if n.name=='C'and len(n.props)>=3 and all(isinstance(x,int)for x in n.props[1:3]):ch[n.props[2]].append(n.props[1]);out[n.props[1]].append(n.props[2])
def kids(k,n,s=None):return [objs[i]for i in ch[k]if i in objs and objs[i].name==n and(s is None or text(objs[i].props[2])==s)]
body=next(x for x in objs.values()if x.name=='Model'and text(x.props[1])=='Body');geo=kids(body.props[0],'Geometry','Mesh')[0];sk=kids(geo.props[0],'Deformer','Skin')[0];cs=kids(sk.props[0],'Deformer','Cluster');rows={};W=np.zeros((10286,len(cs)));names=[]
p=properties(body);rr=Rotation.from_euler('xyz',p.get('Lcl Rotation',[0,0,0]),degrees=True);s0=np.array(p.get('Lcl Scaling',[1,1,1]));P=rr.apply(geo.value('Vertices').reshape(-1,3)*s0)+np.array(p.get('Lcl Translation',[0,0,0]))
for j,c in enumerate(cs):
 b=kids(c.props[0],'Model')[0];name=text(b.props[1]);M=c.value('TransformLink').reshape(4,4).T;rows[name]=(b,c,M);names.append(name);ix=c.value('Indexes');w=c.value('Weights')
 if ix is not None and w is not None:W[ix,j]=w
assert set(source)=={'Eye_L','Eye_R'}
ref=np.diag([-1.,1.,1.])
for name,r in source.items():
 b,c,M=rows[name];father=next(objs[j]for j in out[b.props[0]]if j in objs and objs[j].name=='Model');parent=text(father.props[1]);assert parent==r['actualSourceParent']=='Head'
 L=np.linalg.inv(rows[parent][2])@M;axis=L[:3,:3];sc=np.linalg.norm(axis,axis=0);rot=axis/sc
 u=ref@Rotation.from_quat(r['actualSourceNeutralLocalRotationXYZW']).as_matrix()@ref
 dr=float(np.degrees(Rotation.from_matrix(rot.T@u).magnitude()));trans=float(np.linalg.norm(L[:3,3]-ref@np.asarray(r['actualSourceNeutralLocalTranslation']))*1000)
 w=W[:,names.index(name)];act=w>0;ww=W[act].sum(1)
 r.update({'actualNativeFBXParent':parent,'actualNativeBindLocalTranslation':L[:3,3].tolist(),'actualNativeBindLocalScale':sc.tolist(),'actualSourceNeutralReflectedAngularResidualDeg':dr,'actualSourceNeutralReflectedTranslationResidualMM':trans,'actualNativeEyeWeightedV':int(act.sum()),'actualRawEyeWeightMinMax':[float(w[act].min()),float(w[act].max())],'actualNativeTotalWeightSumOnEyeRowsMinMax':[float(ww.min()),float(ww.max())],'actualNativeEyeNeutralGeometryBoundsMM':(np.vstack((P[act].min(0),P[act].max(0)))*1000).tolist(),'actualNativeBindSHA':sha(M.tobytes())})
mods=kids(geo.props[0],'Deformer','BlendShape');keys=[]
for b in mods:
 for c in kids(b.props[0],'Deformer','BlendShapeChannel'):
  keys.append(text(c.props[1]))
assert keys[17:19]==['vrc_lookup','vrc_lookdown']
o={'actualOriginalArchiveSHA':sha(Z.read_bytes()),'actualOriginalFBXSHA':sha(raw),'actualOriginalEmbeddedUnityFBXByteExact':True,'actualUnityPrefabSHA':sha(pf),'actualNativeModelImporterSHA':sha(importer),'actualUnityDescriptorEyeMeshGUID':meshguid,'actualDescriptorSourceRendererNativeObject':objname(rd),'actualOriginalAuthorEyelidShapeIndices':idx,'actualNativeRawFBXShapeLabelsAtDescriptorIndices':[None,keys[17],keys[18]],'actualDescriptorEyeSourceFieldNames':['eyesLookingStraight','eyesLookingUp','eyesLookingDown','eyesLookingLeft','eyesLookingRight'],'actualSourceNeutralEyeMapping':source,'actualNativeRawWeightSumResidualMax':float(np.max(abs(W.sum(1)-1))),'actualNativeRawWeightNegativeRows':int((W<0).any(1).sum()),'scope':'Actual original creator Sick.prefab direct native Eye_L/Eye_R Transform references and neutral reflected bind matching; selected authored Up/Down rotations and selected VRC target shape Vertex deltas not decoded. Original eyelid integer metadata matches raw FBX blendshape channel order, not proven Unity importer runtime readback. No Unity/SDK/runtime claim.'}

# Selected actual author source controls are part of the known input, not a held truth.
assert sha(pf)==o['actualUnityPrefabSHA'] and re.search(r'enableEyeLook: (\d+)',s)[1]=='1' and re.search(r'eyelidType: (\d+)',ss)[1]=='2'
o['actualEyeLookEnabled']=True
o['actualEyelidType']=2
opts=components(P,polies(geo.value('PolygonVertexIndex')))
ocular={}
for i in (12,13):
 r=opts[i];ix=np.array(r['rawVIndices'])
 ocular[str(i)]={'actualV':len(ix),'actualEyeBoneWeights':{name:int((W[ix,names.index(name)]>0).sum())for name in ('Eye_L','Eye_R')}}
o['actualFixedNativeIrisComponents']=ocular
eye=(W[:,names.index('Eye_L')]+W[:,names.index('Eye_R')])>0
qout={}
for cap,k in (('Up','vrc_lookup'),('Down','vrc_lookdown')):
 r=re.search(r'    eyesLooking'+cap+r':\n(?:(?!    eyesLooking|    eyelidType).+\n)*',ss)[0]
 assert re.search(r'linked: 1',r)
 q={name:quat(re.search(r'\b'+label+r': (\{[^}]+\})',r)[1])for name,label in (('Eye_L','left'),('Eye_R','right'))}
 rec={'actualDescriptorSourceField':'eyesLooking'+cap,'actualLinked':True,'actualNativeLidShapeLabel':k,'sourceEyeControls':{}}
 for name,v in q.items():
  n=float(np.linalg.norm(v));R0=Rotation.from_quat(v);a=np.degrees(R0.as_rotvec());assert abs(n-1)<1e-6 and 1<abs(a[0])<15 and abs(a[1])+abs(a[2])<1e-8
  rec['sourceEyeControls'][name]={'sourceLocalXYZW':v.tolist(),'quaternionNorm':n,'actualRotationVectorDegUnity':a.tolist(),'actualReflectionNativeRotationVectorDeg':np.degrees(Rotation.from_matrix(ref@R0.as_matrix()@ref).as_rotvec()).tolist()}
 c=next(c for b in mods for c in kids(b.props[0],'Deformer','BlendShapeChannel')if text(c.props[1])==k)
 shp=kids(c.props[0],'Geometry','Shape');assert len(shp)==1 and np.all(np.asarray(c.value('FullWeights'))==100)
 ix=shp[0].value('Indexes');dv=shp[0].value('Vertices').reshape(-1,3);d=np.zeros_like(P);d[ix]=rr.apply(dv*s0)
 assert np.isfinite(d).all() and len(ix)==len(np.unique(ix)) and float(np.linalg.norm(d,axis=1).max())>.0002
 rec.update({'actualFullWeight100':True,'actualSourceShapeSparseRows':len(ix),'actualSourceShapeActiveRows':int((np.linalg.norm(d,axis=1)>1e-7).sum()),'actualNativeShapeDeltaMaxMM':float(np.linalg.norm(d,axis=1).max()*1e3),'actualNativeShapeDeltaSHA':sha(d.tobytes()),'actualNativeShapeEyeWeightedSupportV':int((np.any(d!=0,axis=1)&eye).sum()),'actualNativeShapeEyeWeightedDeltaMaxMM':float(np.linalg.norm(d[eye],axis=1).max()*1e3)})
 qout[cap.lower()]=rec
o['actualKnownSourceSelectedControls']=qout
o['scope']='Actual creator serialized input controls only; selected author Up/Down quaternions and direct native shape control decoded for source eligibility, no candidate output or view. Raw FBX channel order is not Unity importer runtime verification. No independent target shape or Unity runtime truth.'
(D/'source-controls-qualification.json').write_text(json.dumps(o,indent=2)+'\n');print('SHA',sha((D/'source-controls-qualification.json').read_bytes()));print(json.dumps(o,indent=2))
