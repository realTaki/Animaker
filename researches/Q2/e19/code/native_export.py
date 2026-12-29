"""Preserve entire actual Sick source native FBX structure; replace only one Body rest POSITION array in each candidate."""
import os
from pathlib import Path
import sys,json,hashlib,time,ast,struct,zlib,collections
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).parent;R=Path(os.environ['ANIMAKE_REPO']);sys.path[:0]=[os.environ['ANIMAKE_DONOR_HELPERS'],str(R/'base/qa')]
from donor_probe import raw_zip,mesh_data,FBX,text,properties
from tiny_glb import write
from strict_crossing_gate import mesh
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rawsha(x):return hashlib.sha256(x).hexdigest()
s=ast.parse(Path(os.environ['ANIMAKE_EXPORT_FBX_HELPER']).read_text());need={'Span','readspans','repl'}
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,(ast.ClassDef,ast.FunctionDef))and x.name in need],type_ignores=[]),'original_native_writer_helpers','exec'))
def norms(P,T):
 a=np.zeros_like(P);n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
 for i in range(3):np.add.at(a,T[:,i],n)
 return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-30)
def compare_properties(a,b,mod,m):
 assert a.name==b.name and len(a.kids)==len(b.kids)and a.count==b.count and a.tail==b.tail
 if a.prop!=b.prop:m.append(a.off);assert mod[a.off]==b.prop
 for u,v in zip(a.kids,b.kids):compare_properties(u,v,mod,m)
def skin_equal(x,y):return len(x)==len(y)and all(a[0]==b[0]and np.array_equal(a[1],b[1])and np.array_equal(a[2],b[2])for a,b in zip(x,y))
if __name__=='__main__':
 st=time.monotonic();sdir=D/'solver-repair';fr=json.loads((sdir/'candidate-freeze.json').read_text());assert fr['bothFitSuccess']
 obs=json.loads((D/'observations/registration-and-observations.json').read_text());a=np.array(obs['registeredDonorAffineScale']);shift=np.array(obs['registeredDonorAffineShift'])
 old=np.load(D/'private-donor/registered-donor.npz');P,I,active,u=[old[k]for k in ('P','I','active','nativeIndices')]
 raw=raw_zip('Sick_v1.1.zip','Sick.fbx');assert rawsha(raw)=='320ed1613cef3ff2aba3445ece04839eb4ff9d210a00071d13f809d795a2c074'
 g=mesh_data(raw);Y=g['Body'];assert np.array_equal(Y['P'][u]*a+shift,P)
 fb=FBX(raw);objs={x.props[0]:x for x in fb.tree('Objects').kids if x.props and isinstance(x.props[0],int)}
 conn=collections.defaultdict(list)
 for x in fb.tree('Connections').kids:
  if x.name=='C'and len(x.props)>=3 and all(isinstance(z,int)for z in x.props[1:3]):conn[x.props[1]].append(x.props[2])
 body=None;model=None
 for obj in objs.values():
  if obj.name!='Geometry' or text(obj.props[2])!='Mesh':continue
  for k in conn[obj.props[0]]:
   if k in objs and objs[k].name=='Model'and text(objs[k].props[1])=='Body':body=obj;model=objs[k]
 assert body is not None and len(body.value('Vertices'))//3==len(Y['P'])
 m=properties(model);R0=Rotation.from_euler('xyz',m.get('Lcl Rotation',[0,0,0]),degrees=True);S=np.array(m.get('Lcl Scaling',[1,1,1]));t=np.array(m.get('Lcl Translation',[0,0,0]));rawP=body.value('Vertices').reshape(-1,3);assert np.allclose(R0.apply(rawP*S)+t,Y['P'],atol=1e-15,rtol=0)
 roots,tail=readspans(raw);objroot=next(k for k in roots if k.name==b'Objects');gs=next(k for k in objroot.kids if k.objid()==body.props[0]);pos=gs.path(('Vertices',));foot=raw[tail:];assert foot[:13]==b'\0'*13;magic=foot[13:29];pad=(-(tail+29))%16;assert foot[29:29+pad]==b'\0'*pad and struct.unpack_from('<I',foot,29+pad)[0]==7400
 out=D/'private-native-output';out.mkdir(mode=0o700,exist_ok=True);rec={};names=['Eye_Blink_L','Eye_Blink_R','Mouth_A'];deltas=[Y['shapes'][k][u]*a for k in names]
 for k in ('A','B'):
  s0=time.monotonic();fn=sdir/'private-candidates'/f'{k}.npz';assert sha(fn)==fr['candidates'][k];cand=np.load(fn);Q=cand['P'];assert np.array_equal(cand['I'],I)and np.array_equal(Q[~active],P[~active])and np.array_equal(Q[:,:2],P[:,:2])
  dz=(Q-P)/a;delta=R0.inv().apply(dz)/S
  A=rawP.copy();A[u[active]]+=delta[active];assert np.array_equal(A[np.setdiff1d(np.arange(len(A)),u[active])],rawP[np.setdiff1d(np.arange(len(A)),u[active])])
  mod={pos.off:repl(pos,A)};output=raw[:27];o=27
  for z in roots:
   b=z.write(o,mod);output+=b;o+=len(b)
  output+=b'\0'*13+magic+b'\0'*((-o-29)%16)+foot[29+pad:]
  nr,_=readspans(output);diff=[]
  for a0,b0 in zip(roots,nr):compare_properties(a0,b0,mod,diff)
  assert diff==[pos.off] and len(nr)==len(roots)
  g0=mesh_data(output);assert g0.keys()==g.keys()
  Z=g0['Body'];p1=Z['P'][u]*a+shift;assert np.allclose(p1,Q,atol=3e-12,rtol=0)
  rawOutside=np.setdiff1d(np.arange(len(Y['P'])),u[active]);assert np.array_equal(Z['P'][rawOutside],Y['P'][rawOutside])
  for name,Z0 in g0.items():
   Y0=g[name]
   for prop in ['T','TU','TN','TM','mat']:
    if prop=='mat':assert Z0[prop]==Y0[prop]
    elif Z0[prop] is None:assert Y0[prop] is None
    else:assert np.array_equal(Z0[prop],Y0[prop])
   assert Z0['shapes'].keys()==Y0['shapes'].keys() and all(np.array_equal(v,Y0['shapes'][s])for s,v in Z0['shapes'].items())
   assert skin_equal(Z0['skin'],Y0['skin'])
   if name!='Body':assert np.array_equal(Z0['P'],Y0['P'])
  fn=out/f'{k}-Sick-native-local.fbx';fn.write_bytes(output)
  # Genuine standard aligned geometry diagnostic with preserved actual selected donor morph position deltas, no claim full native skin GLB transfer.
  fn2=out/f'{k}-registered-local.glb';prim={'attributes':{'POSITION':Q,'NORMAL':norms(Q,I)},'indices':I.ravel(),'material':0,'targets':[{'POSITION':d}for d in deltas]}
  write(fn2,[{'name':'Donor_main_skin','mesh':0}],[{'name':'Donor_main_skin','weights':[0.,0.,0.],'extras':{'targetNames':names},'primitives':[prim]}],materials=[{'name':'geometric clay','doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.8,.77,.72,1],'roughnessFactor':.8}}])
  _,x,j,_=mesh(fn2,'Donor_main_skin',0);assert np.array_equal(x,Q.astype('f4').astype(float))and np.array_equal(j,I)
  for name,d in zip(names,deltas):
   _,x,j,_=mesh(fn2,'Donor_main_skin',0,{name:1.});assert np.array_equal(x,Q.astype('f4').astype(float)+d.astype('f4').astype(float))
  rec[k]={'nativeFBX_SHA':sha(fn),'standardDiagnosticGLBSHA':sha(fn2),'nativeSourceRestPOSITIONOnlyChanged':True,'nativePropertyCountChanged':len(diff),'nativeSourceAllOtherGeometryExact':True,'nativeAllOriginalMorphChannelsAndWeightsExact':True,'nativeBodyMorphChannels':len(Y['shapes']),'nativeBodySkinClusters':len(Y['skin']),'nativeSourceCornerUVAndStoredNormalsExact':True,'nativeRegisteredReadbackMaxErrorM':float(abs(p1-Q).max()),'nativeChangedBodyWorldPositions':int(np.any(Z['P']!=Y['P'],axis=1).sum()),'standardGLBRestAndNamedMorphExactReadback':True,'diagnosticStandardGLBMorphNames':names,'nativeAuthoredNormalsPreservedButNotRecomputed':True,'elapsedSeconds':time.monotonic()-s0}
  print(k,rec[k],flush=True)
 (D/'native-export-receipt.json').write_text(json.dumps({'elapsedNativeExportSec':time.monotonic()-st,'originalNativeSHA':rawsha(raw),'arms':rec,'sourceTargetTruthNotAccessed':True},indent=2)+'\n')
