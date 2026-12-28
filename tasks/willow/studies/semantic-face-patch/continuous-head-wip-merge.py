"""Integrate exact independently checked jaw WIP and corrected physical
ear relief from same previous carrier. No refit, no cosmetics, no changed
topology. Verify old P/N/I/UV metadata and exact shared ear seam before
transferring only two pinna POSITION/NORMAL accessors. All skin/eyes/lips/
brows/neck/materials from frozen current jaw asset preserved.
"""
import os
from pathlib import Path
from collections import defaultdict
import ast,struct,copy,json,hashlib,sys,numpy as np
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
stem='continuous-head-current-wip';baseline='continuous-broad-orbit-full';jaw='continuous-jaw-coupled';ear='continuous-ear-clearance'
tree=ast.parse(Path(__file__).with_name('continuous-jaw-meridians.py').read_text())
for name in ('parse','weld','edges','facet'):
 f=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==name);exec(compile(ast.Module(body=[f],type_ignores=[]),'<existing actual geometry helpers>','exec'),globals())
J=lambda s:json.loads((D/(s+'-mesh.json')).read_text())
b,p,e=[J(s)for s in [baseline,jaw,ear]];r=copy.deepcopy(p)
assert all(e[k]==b[k]for k in range(15)if k not in (7,8))
assert all(p[k]==b[k]for k in range(15)if k!=0)
# Exact same real ear skin ring counterpart positions and stored normals in
# f2 mesh. Physical jaw edits kept them unchanged.
S=np.asarray(p[0]['P'],np.float32);N=np.asarray(p[0]['N'],np.float32)
idx={tuple(q):i for i,q in enumerate(S)};shared=[];sharedNormalAngular=[];oldSkinN=np.asarray(b[0]['N'],np.float32)
for k in (7,8):
 assert p[k]==b[k]and e[k]['F']==b[k]['F'] and e[k]['faces']==b[k]['faces']
 pe=np.asarray(e[k]['P'],np.float32);ne=np.asarray(e[k]['N'],np.float32);pb=np.asarray(b[k]['P'],np.float32);nb=np.asarray(b[k]['N'],np.float32)
 assert np.array_equal(pe[:108],pb[:108])and np.array_equal(ne[:36],nb[:36])
 for q,n in zip(pe[:36],ne[:36]):
  j=idx[tuple(q)];assert np.array_equal(S[j],q)and np.array_equal(N[j],oldSkinN[j]);shared.append(j);sharedNormalAngular.append(float(np.degrees(np.arccos(np.clip(np.dot(N[j].astype(float)/np.linalg.norm(N[j].astype(float)),n.astype(float)/np.linalg.norm(n.astype(float))),-1,1)))))
 r[k]=e[k]
# Exact actual geometry whole after transfer, not inferred from separate
# candidate passes. Physical neck is only boundary; pigment separate.
A,I=weld(r[:11]);B,K=weld(r);oldA,oldI=weld(p[:11]);assert np.array_equal(I,oldI)
s=exact(A,I,np.ones(len(I),bool));ss=exact(B,K,np.ones(len(K),bool));E=edges(I);bd=sum(len(v)==1 for v in E.values());bad=sum(len(v)>2 or(len(v)==2 and v[0][1:]!=v[1][1:][::-1])for v in E.values());n,l=facet(A,I);nb,lb=facet(B,K)
assert not len(s)and not len(ss)and bad==0 and bd==30 and l.min()>1e-12 and lb.min()>1e-12
raw0=(D/(jaw+'.glb')).read_bytes();raw1=(D/(ear+'.glb')).read_bytes();rawB=(D/(baseline+'.glb')).read_bytes()
g0,z0=parse(raw0);g1,z1=parse(raw1);gb,zb=parse(rawB);g=copy.deepcopy(g0);buf=bytearray(z0)
assert g0['nodes']==g1['nodes']==gb['nodes'] and g0['meshes']==g1['meshes']==gb['meshes']
for key in ('materials','textures','images','samplers','bufferViews','scenes','extensionsUsed'):
 assert g0.get(key)==g1.get(key)==gb.get(key),key
changed=[]
for k in (7,8):
 pr=g['meshes'][k]['primitives'][0]
 for sem,key in [('POSITION','P'),('NORMAL','N')]:
  ai=pr['attributes'][sem];ac=g['accessors'][ai];vw=g['bufferViews'][ac['bufferView']]
  assert {k:v for k,v in g0['accessors'][ai].items()if k not in ('min','max')}=={k:v for k,v in g1['accessors'][ai].items()if k not in ('min','max')}
  def view(raw):
   return np.ndarray((ac['count'],3),dtype='<f4',buffer=raw,offset=vw.get('byteOffset',0)+ac.get('byteOffset',0),strides=(vw.get('byteStride',12),4))
  q=view(buf);assert np.array_equal(q,view(zb))and np.array_equal(q,np.asarray(p[k][key],np.float32));u=view(z1);assert np.array_equal(u,np.asarray(e[k][key],np.float32));q[:]=u
  if 'min'in ac:ac['min']=u.min(0).tolist()
  if 'max'in ac:ac['max']=u.max(0).tolist()
  changed.append(ai)
# Every unrelated accessor's metadata and bytes exact. Old shared vertex
# colors, face materials and skin UV all unchanged.
assert all(a==g0['accessors'][i]for i,a in enumerate(g['accessors'])if i not in changed)
dts={5126:4,5125:4,5123:2,5122:2,5121:1,5120:1};comps={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}
for i,a in enumerate(g['accessors']):
 if i in changed:continue
 v=g['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);sz=dts[a['componentType']]*comps[a['type']];stride=v.get('byteStride',sz)
 for t in range(a['count']):assert buf[o+t*stride:o+t*stride+sz]==z0[o+t*stride:o+t*stride+sz]
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4)
blob=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(stem+'.glb')).write_bytes(blob);(D/(stem+'-mesh.json')).write_text(json.dumps(r,indent=2)+'\n')
sha=lambda x:hashlib.sha256(x).hexdigest()
out={'scope':'Original current head WIP exact union of same-carrier jaw and ear candidates with whole strict recheck; no model fit, no material alteration, no full art acceptance.','jawActualGlbSha256':sha(raw0),'earActualGlbSha256':sha(raw1),'earParentGlbSha256':sha(rawB),'combinedActualGlbSha256':sha(blob),'combinedActualMeshJsonSha256':sha((D/(stem+'-mesh.json')).read_bytes()),'changedPositionNormalAccessors':changed,'unrelatedAccessorsExact':len(g['accessors'])-len(changed),'allSkinEyesLipsNeckPigmentExact':all(r[k]==p[k]for k in range(15)if k not in (7,8)),'actualSharedEarSkinPAndOriginalIndependentNormalsPreserved':len(set(shared)),'maxActualNormalizedSkinEarStoredNormalAngleDegrees':max(sharedNormalAngular),'earRootsBackOuterExact':108,'actualPhysicalWeldedV':len(A),'actualPhysicalT':len(I),'actualAllWeldedV':len(B),'actualAllT':len(K),'boundary':bd,'badEdges':bad,'strictPhysicalPairs':s.tolist(),'strictAllIncludingPigmentPairs':ss.tolist(),'minimumPhysicalArea':float(l.min()/2),'minimumAllArea':float(lb.min()/2)}
(D/(stem+'-receipt.json')).write_text(json.dumps(out,indent=2)+'\n');print(out)
