"""One localized angle-driven shape corrective from actual native Preserve Volume in one training pose; standard append-only glTF."""
import json,sys,struct,hashlib,time
from pathlib import Path
import numpy as np
import inspect_source as S
R=Path(__file__).resolve().parent;C=R/'candidate'
def glb_axes(x):return np.asarray(x)[:,[0,2,1]]*np.array([1,1,-1])
def support(j,b,M,ni):
 A,F,p=S.geom(j,b,ni);P=A['POSITION'].astype(float);U=S.vec(M[86,:3,3]-M[85,:3,3]);E=M[86,:3,3];t=(P-E)@U;r=np.linalg.norm(P-E-t[:,None]*U,axis=1);sp=np.sum(A['WEIGHTS_0']*np.isin(A['JOINTS_0'],[9,11]),axis=1)
 # exact one-sided semantic two-bone support; C2 axial/radial falloff. No held-shape target or contacts in fit.
 ax=np.maximum(1-(t/.075)**2,0)**3;v=np.clip((r-.085)/.015,0,1);ra=1-(6*v**5-15*v**4+10*v**3)
 return A,F,p,ax*ra*(sp>=.999)*(r<.1),t,r
def geom_norm(P,F):
 T=P[F];G=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);n=np.zeros_like(P)
 for i in range(3):np.add.at(n,F[:,i],G)
 return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
def normal_delta(P,F,N,D):
 V=P+D;g0=geom_norm(P,F);g1=geom_norm(V,F);moved=np.any(D!=0,axis=1);axis=np.cross(g0,g1);dot=np.einsum('ij,ij->i',g0,g1);normal_guard=bool(np.all(dot[moved]>-.99));normal_min=float(dot[moved].min());assert np.all(dot[moved]>-1+1e-10)
 Q=N+np.cross(axis,N)+np.cross(axis,np.cross(axis,N))/np.maximum(1+dot[:,None],1e-10)
 Q/=np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-30)
 out=np.zeros_like(P);out[moved]=Q[moved]-N[moved];return out.astype(np.float32),normal_guard,normal_min
def make_buffer(j,b):
 b=bytearray(b)
 def append(x,typ,vertex=False):
  x=np.ascontiguousarray(x,np.float32);b.extend(b'\0'*((-len(b))%4));off=len(b);b.extend(x.tobytes())
  v=dict(buffer=0,byteOffset=off,byteLength=x.nbytes)
  if vertex:v['target']=34962
  j['bufferViews'].append(v);a=dict(bufferView=len(j['bufferViews'])-1,componentType=5126,count=len(x),type=typ,min=x.min(0).reshape(-1).tolist(),max=x.max(0).reshape(-1).tolist())
  j['accessors'].append(a);return len(j['accessors'])-1
 return b,append
def write(j,b,p):
 j['buffers'][0]['byteLength']=len(b);t=json.dumps(j,separators=(',',':'),allow_nan=False).encode();t+=b' '*((-len(t))%4);p.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(t)+8+len(b))+struct.pack('<II',len(t),0x4e4f534a)+t+struct.pack('<II',len(b),0x004e4942)+b)
def driver(angle,rest,train):
 return np.clip(((1-np.cos(np.deg2rad(angle)/2))-(1-np.cos(np.deg2rad(rest)/2)))/((1-np.cos(np.deg2rad(train)/2))-(1-np.cos(np.deg2rad(rest)/2))),0,1)
def read_unchecked(path):
 d=Path(path).read_bytes();ln=struct.unpack_from('<I',d,12)[0];return json.loads(d[20:20+ln]),d[28+ln:]
def main():
 start=time.monotonic();src=Path(sys.argv[1]);j,b=S.read(src);p=json.load(open(R/'protocol.json'));old_b=b;rest=S.world(j);ro={x['name']:x for x in S.sample_roster(j,b)}
 train=next(a for a in j['animations'] if a['name']==p['training']['clip']);M=S.pose(j,b,train,p['training']['time']);bt=S.bend(M);br=S.bend(rest)
 assert abs(bt-p['training']['angleDeg'])<1e-7
 T=np.load(C/'training-private.npz');receipt=json.load(open(C/'teacher-receipt.json'));assert receipt['teacherArraySHA256']==S.sha(C/'training-private.npz')
 rows={};bb,append=make_buffer(j,b)
 for ni in (190,192):
  name=j['nodes'][ni]['name'];A,F,pr,g,t,r=support(j,old_b,rest,ni);P=A['POSITION'].astype(float);N=A['NORMAL'].astype(float);sel=g>0
  Q,K=S.deform(j,old_b,M,ni,A);native=glb_axes(T[name+'_A']);dq=glb_axes(T[name+'_DQ']);base=glb_axes(T[name+'_base'])
  assert np.array_equal(F,T[name+'_I']) and np.max(np.abs(base[sel]-P[sel]))<3e-7 and np.max(np.abs(base-P))<1e-6, (name,np.max(np.abs(base-P)))
  discrepancy=np.linalg.norm(Q[sel]-native[sel],axis=1);assert discrepancy.max()<.0002,(name,discrepancy.max(),'native vs glTF LBS mismatch')
  D=np.zeros_like(P);D[sel]=np.linalg.solve(K[sel,:3,:3],((dq-native)[sel]*g[sel,None])[...,None])[...,0]
  assert np.isfinite(D).all();bound_guard=bool(np.linalg.norm(D,axis=1).max()<.05);above50=int((np.linalg.norm(D,axis=1)>=.05).sum())
  DN,normal_guard,normal_min=normal_delta(P,F,N,D)
  D=D.astype(np.float32);j['meshes'][j['nodes'][ni]['mesh']]['extras']={'targetNames':['Elbow_L_volume_corrective']};j['meshes'][j['nodes'][ni]['mesh']]['weights']=[0.0]
  pr['targets']=[{'POSITION':append(D,'VEC3',True),'NORMAL':append(DN,'VEC3',True)}]
  assert not np.any(D[~sel]) and not np.any(DN[~sel])
  rows[name]=dict(vertices=len(P),triangles=len(F),localSupportCount=int(sel.sum()),actualMovedRows=int(np.any(D!=0,1).sum()),normalMovedRows=int(np.any(DN!=0,1).sum()),maximumDeltaMm=float(np.linalg.norm(D,axis=1).max()*1000),boundGuardUnder50mm=bound_guard,rowsAtLeast50mm=above50,normalGuardAboveMinusPoint99=normal_guard,minRelativeGeometricNormalDot=normal_min,actualNativeLBSMaxReadbackMm=float(discrepancy.max()*1000),nativeDQTeacherLocalizedRMSMm=float(np.sqrt(np.mean(np.sum(((dq-native)[sel]*g[sel,None])**2,axis=1)))*1000),minimumLocalLBSMatrixSingularValue=float(np.linalg.svd(K[sel,:3,:3],compute_uv=False).min()),noChangeOutside=True)
 # Full original key roster for only selected native clips, shared angle-driven scalar. Append same output accessor for both targets.
 clips={}
 for a in j['animations']:
  if a['name'] not in p['bakedClips']:continue
  q=ro[a['name']];tgt=next(c for c in a['channels'] if c['target']=={'node':86,'path':'rotation'});ti=a['samplers'][tgt['sampler']]['input'];v=driver(q['angles'],br,bt).astype(np.float32).reshape(-1)
  out=append(v,'SCALAR');ss=len(a['samplers']);a['samplers'].append(dict(input=ti,output=out,interpolation='LINEAR'))
  for n in (190,192):a['channels'].append(dict(sampler=ss,target=dict(node=n,path='weights')))
  clips[a['name']]=dict(keys=len(v),min=float(v.min()),max=float(v.max()),sourceInputAccessor=ti)
 out=C/'B-corrected.glb';write(j,bb,out)
 # Read exact actual native glTF bytes; all prior assets and all weight/index arrays unchanged.
 q,b2=read_unchecked(out);orig,ob=S.read(src)
 assert b2[:len(ob)]==ob and q['accessors'][:len(orig['accessors'])]==orig['accessors'] and q['bufferViews'][:len(orig['bufferViews'])]==orig['bufferViews']
 for i,m in enumerate(orig['meshes']):
  if i not in [orig['nodes'][k]['mesh'] for k in (190,192)]:assert q['meshes'][i]==m
  else:
   a=q['meshes'][i]['primitives'][0];b0=m['primitives'][0];assert all(a[k]==v for k,v in b0.items())
 assert q['nodes']==orig['nodes'] and q['skins']==orig['skins'] and q['materials']==orig['materials'] and q['textures']==orig['textures'] and q['images']==orig['images']
 for a,a0 in zip(q['animations'],orig['animations']):
  assert a['name']==a0['name'] and a['channels'][:len(a0['channels'])]==a0['channels'] and a['samplers'][:len(a0['samplers'])]==a0['samplers']
  assert len(a['channels'])==len(a0['channels'])+(2 if a['name'] in p['bakedClips'] else 0)
 result=dict(scope='One genuine actual native DQ teacher training pose, fixed semantic axial/radial correction, standard GLB morph and baked native angle driver; no held geometry evaluation during fit',sourceSHA256=S.sha(src),candidateSHA256=S.sha(out),allOldBinaryAndAccessorsExact=True,allOldSceneAnimationsExact=True,sourceTopologyAndWeightsExact=True,rejectedDiagnostic=True,prefitSafetyGatePassed=all(x['boundGuardUnder50mm'] and x['normalGuardAboveMinusPoint99'] for x in rows.values()),rows=rows,bakedClips=clips,restBendDeg=float(br),trainBendDeg=float(bt),seconds=time.monotonic()-start)
 (C/'build-receipt.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
