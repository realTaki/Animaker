"""One bounded source-native posterior hair host compatibility repair.
Fixed 59,879T and exact atlas UV/J/W/I, actual prior source topology. Update only
one source scalp-support component and the four measured rest offending rear owners;
derive clearance from actual physical host and same native sampled motions, no art score fit."""
from pathlib import Path
import sys,json,hashlib,struct,time,collections
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
D=Path(__file__).parent;R=Path(sys.argv[1]);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
from strict_crossing_gate import cross_exact
src=D/'stage/pilot-prior-assisted.glb';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(src)=='5497a3cad96ca92a4e94db6a96bb8551a6648c1989fa8b89facf382228c18596'
diagnostic=json.loads((D/'stage/prior-contact-diagnosis.json').read_text());assert diagnostic['candidateSHA']==sha(src)
g=PosedGLB(src);parts=g.parts();by={q.name:q for q in parts};raw=src.read_bytes();jl=struct.unpack_from('<I',raw,12)[0];off=28+jl;doc=g.doc;buf=bytearray(raw[off:]);old=bytes(buf);start=time.monotonic()
SURF={name:(node,p)for node,_,name,p in g.surfaces()}
capname='Hair.Prior.ScalpSupport/0';cap=by[capname]
mid=np.array([0.,1.558,.002]);head=by['Head · native CC0 shared skin carrier/0'];tri=head.points[head.triangles]-mid
A=tri[:,0];E1=tri[:,1]-A;E2=tri[:,2]-A;s0=-A;Q=np.cross(s0,E1);num=np.einsum('ij,ij->i',E2,Q)
def rad(p):
 V=p-mid;rr=np.linalg.norm(V,axis=1);unit=V/np.maximum(rr[:,None],1e-15);result=[]
 for d in unit:
  h=np.cross(d,E2);det=np.einsum('ij,ij->i',E1,h);valid=abs(det)>1e-12;inv=np.divide(1,det,out=np.zeros_like(det),where=valid)
  u=np.einsum('ij,ij->i',s0,h)*inv;v=Q@d*inv;t=num*inv
  keep=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>.005)&(t<.23)
  result.append(np.max(t[keep]) if np.any(keep)else np.nan)
 h=np.asarray(result);return h,rr,unit
# Source paired cap 8 longitudinal x 33 angular stations; both actual native source charts.
p0=g.array(SURF[capname][1]['attributes']['POSITION']).astype(float);f0=cap.triangles;assert len(p0)==2*8*33
# Conservative dense barycentric ray samples per native triangle (not new mesh).
bary=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
sample=np.einsum('ki,tij->tkj',bary,p0[f0]).reshape(-1,3)
support,rr,_=rad(sample);desired=(support+.0012-rr);needed=np.where(np.isfinite(desired),np.maximum(desired,0),0)
req=needed.reshape(len(f0),len(bary)).max(1)*1.12
d=np.zeros(len(p0));np.maximum.at(d,f0.ravel(),np.repeat(req,3))
grid=d.reshape(2,8,33).max(0)
# Both real source inner/outer share one control at each named source station.
# Native cap wraps: equal seam endpoint clearance. Smooth broad field, maintain required lower bound.
grid[:,0]=grid[:,-1]=np.maximum(grid[:,0],grid[:,-1])
smoothed=gaussian_filter(grid[:,:-1],sigma=(.65,1.15),mode=('nearest','wrap'))
smoothed=np.c_[smoothed,smoothed[:,0]]
final=np.minimum(.012,np.maximum(grid,smoothed))
# No camera-fit or density change. Exact current host physical radial direction.
capD=np.tile(final.ravel(),2);_,_,direction=rad(p0);capNew=p0+capD[:,None]*direction
# Preserve actual original authored shading relationship by transporting local surface tangent frames.
def geomNormal(P,F):
 n=np.zeros_like(P);q=P[F];a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for i in range(3):np.add.at(n,F[:,i],a)
 return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
def transported(P,Q,F,N):
 n0=geomNormal(P,F);n1=geomNormal(Q,F);v=np.cross(n0,n1);c=np.sum(n0*n1,axis=1)
 out=N+np.cross(v,N)+np.divide(np.cross(v,np.cross(v,N)),(1+c)[:,None],out=np.zeros_like(N),where=(1+c)[:,None]>.1)
 out/=np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-20)
 return out,float(np.degrees(np.arccos(np.clip(c,-1,1))).max())
# Rest side hair witnesses identify four specific original components and three actual coat parts.
owners={r['a']for r in diagnostic['priorAssistedNewRest']['bodyGarment']['owners']}
assert owners=={'Hair.Prior.RearLeaf.01/0','Hair.Prior.RearLeaf.09/0','Hair.Prior.UnderOrWisp.26/0','Hair.Prior.UnderOrWisp.32/0'}
hostnames={r['b']for r in diagnostic['priorAssistedNewRest']['bodyGarment']['owners']}
assert hostnames=={'Long coat · 10/0','Long coat · 01/0','Long coat · 02/0'}
def sm(x):x=np.clip(x,0,1);return x*x*(3-2*x)
# Measured true witness world support over all five actual samples at y1.235..1.346.
# This broad posterior-local field reaches zero outside the known local coat contact region.
def gate(p):
 x,y,z=p.T
 return sm((y-1.145)/.080)*(1-sm((y-1.350)/.075))*sm((np.abs(x)-.075)/.032)*sm((-.035-z)/.045)
# Source world Z travel in native posed space from actual joints/weights and inverse bind.
sk=g.doc['skins'][0];inv=g.array(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
states=[('Rest',None,0),('HeadTurn+.5','HeadTurn',.5),('HeadTurn1.5','HeadTurn',1.5),('Motion.5','NativeMotionStress',.5),('Motion1.5','NativeMotionStress',1.5)]
requires={-1:[],1:[]};stateStats=[]
for label,clip,t in states:
 pos={q.name:q for q in (parts if not clip else g.parts(clip=clip,time=t))}
 # Actual rear-most *physical* coat envelope from full tested named rear contact owner surfaces.
 host=[pos[n]for n in sorted(hostnames)];hp,hf,_=join(host);cam=Camera([0,1.285,0],.46,180,0,(620,620));hit,_,depth=raster(cam(hp),hf,cam.size,one_sided=False)
 near=maximum_filter(depth,size=3,mode='constant',cval=-np.inf)
 world=g.world(moved=g._at_time(clip,t)if clip else None);move=np.array([world[j]for j in sk['joints']])@inv
 statevals=[]
 for name in sorted(owners):
  att=SURF[name][1]['attributes'];rest=g.array(att['POSITION']).astype(float);I=by[name].triangles;P=pos[name].points
  j=g.array(att['JOINTS_0']).astype(int);w=g.array(att['WEIGHTS_0']).astype(float);m=np.einsum('vj,vjab->vab',w/w.sum(1,keepdims=True),move[j])
  gp=gate(rest);den=gp*m[:,2,2]
  # Same current triangles & barycentric surface sample; fixed geometry support, no per-angle model specialization.
  v0=np.einsum('ki,tij->tkj',bary,rest[I]).reshape(-1,3);v1=np.einsum('ki,tij->tkj',bary,P[I]).reshape(-1,3);de=np.einsum('ki,ti->tk',bary,den[I]).ravel()
  px=cam(v1);xy=np.floor(px[:,:2]).astype(int);ok=(xy[:,0]>=0)&(xy[:,0]<620)&(xy[:,1]>=0)&(xy[:,1]<620)&(de>=.45)&(v0[:,2]<-.075)
  ids=np.flatnonzero(ok);k=xy[ids];dep=near[k[:,1],k[:,0]];d0=v1[ids,2]+dep+.0025
  good=np.isfinite(dep)&(d0>0);ids=ids[good];d0=d0[good];a=d0/np.maximum(de[ids],.45)
  for sign in [-1,1]:
   sel=(np.sign(v0[ids,0])==sign);requires[sign].extend(a[sel].tolist())
  statevals.extend(a.tolist())
 stateStats.append({'state':label,'positiveSampleDemands':len(statevals),'maxMM':float(max(statevals,default=0)*1000),'p95MM':float(np.quantile(statevals,.95)*1000)if statevals else 0})
# Choose a single bounded left/right rest amplitude. Preserve actual upper/outer source geometry, no per-vertex contact chase.
amps={s:min(.024, max(0.,float(np.quantile(v,.97))+.001))if v else 0. for s,v in requires.items()}
def posterior(p):
 p=np.asarray(p,float);z=gate(p)*np.where(p[:,0]<0,amps[-1],amps[1]);out=p.copy();out[:,2]-=z;return out
changedPts={}
for name in sorted(owners):
 p=g.array(SURF[name][1]['attributes']['POSITION']).astype(float);q=posterior(p)
 for a,b in zip(p.astype(np.float32),q.astype(np.float32)):
  if not np.array_equal(a,b):changedPts[a.tobytes()]=b
# Propagate only actually coincident rest positions with same field to shared adjacent owner seam nodes.
# All native J/W are fixed arrays; z-only for all posterior points leaves original spatial owner formula unchanged.
dt={5126:'<f4'}
spans=[];records=[]
def write(idx,x):
 a=doc['accessors'][idx];v=doc['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);x=np.asarray(x,dtype=np.float32);assert x.nbytes==v['byteLength']
 buf[o:o+x.nbytes]=x.tobytes();spans.append((o,x.nbytes))
for name,(node,pr) in SURF.items():
 if not name.startswith('Hair.Prior.'):continue
 at=pr['attributes'];p=g.array(at['POSITION']).astype(float);n=g.array(at['NORMAL']).astype(float);q=p.copy();N=n.copy();F=by[name].triangles
 if name==capname:
  q=capNew;N,turn=transported(p,q,F,n)
 else:
  k=np.array([a.tobytes()in changedPts for a in p.astype(np.float32)])
  if not k.any():continue
  pp=p[k];q[k]=np.asarray([changedPts[a.tobytes()]for a in pp.astype(np.float32)])
  # Coherent analytical spatial field, exact selected point displacement and true inverse-transpose normal.
  e=2e-5;J=np.stack([(posterior(pp+np.eye(3)[i]*e)-posterior(pp-np.eye(3)[i]*e))/(2*e)for i in range(3)],axis=-1)
  assert np.linalg.det(J).min()>.35
  N[k]=np.einsum('vab,vb->va',np.linalg.inv(J).transpose(0,2,1),n[k]);N[k]/=np.maximum(np.linalg.norm(N[k],axis=1,keepdims=True),1e-20)
  turn=float(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',geomNormal(p,F),geomNormal(q,F)),-1,1))).max())
 qq=q.astype(np.float32);NN=N.astype(np.float32);pold=p.astype(np.float32);Nold=n.astype(np.float32)
 changed=np.any(qq!=pold,axis=1)
 if changed.any():
  # Preserve exact untouched normal rows (cap transport numerical roundoff excluded).
  NN[~changed]=Nold[~changed]
  write(at['POSITION'],qq);write(at['NORMAL'],NN)
  # Expand accessor bounds only, unchanged JSON elsewhere.
  doc['accessors'][at['POSITION']]['min']=qq.min(0).tolist();doc['accessors'][at['POSITION']]['max']=qq.max(0).tolist()
  records.append({'name':name,'changedP':int(changed.sum()),'maxMoveMM':float(np.linalg.norm(qq-pold,axis=1).max()*1000),'maxTrueGeometricNormalTurnDeg':turn,'UV_I_J_W_exact':True})
  print(name,records[-1],flush=True)
m=np.zeros(len(buf),bool)
for a,n in spans:m[a:a+n]=True
diff=np.frombuffer(old,np.uint8)!=np.frombuffer(buf,np.uint8);assert not (diff&~m).any()
# Cap and lower rest source materials and all other attributes byte-exact,
# same native node/skin/clip count and same topology.
js=json.dumps(doc,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();js+=b' '*((-len(js))%4);out=b'glTF'+struct.pack('<II',2,12+8+len(js)+8+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf
dst=D/'stage/pilot-prior-repair.glb';dst.write_bytes(out)
ng=PosedGLB(dst);assert sum(len(p.triangles)for p in ng.parts())==59879
# Direct decoded unchanged validity: exact native joints/weights, atlas UVs and original indices for *all* parts.
for (_,_,name,a),(_,_,n,b) in zip(g.surfaces(),ng.surfaces()):
 assert name==n and np.array_equal(g.array(a['indices']),ng.array(b['indices']))
 for k,v in a['attributes'].items():
  if k in ['POSITION','NORMAL']and any(t['name']==name for t in records):continue
  assert np.array_equal(g.array(v),ng.array(b['attributes'][k]))
report={'sourceSHA':sha(src),'candidateSHA':sha(dst),'diagnosisSHA':sha(D/'stage/prior-contact-diagnosis.json'),'sameT':59879,'measuredCapSamples':len(sample),'validCapRays':int(np.isfinite(support).sum()),'capRayDemandMaxMM':float(needed.max()*1000),'capMaxBoundMM':12.,'capActMaxMM':float(capD.max()*1000),'capPairedStationMinMaxMM':[float(capD.min()*1000),float(capD.max()*1000)],'posteriorActualWitnessOwners':sorted(owners),'actualCoatOwners':sorted(hostnames),'nativePoseSampleDemands':stateStats,'posteriorAmpMM':{str(k):v*1000 for k,v in amps.items()},'posteriorMaxBoundMM':24.,'posteriorSameCoincidentRestOwnerPropagation':len(changedPts),'geometryOnlyBINByteDiff':int(diff.sum()),'modified':records,'exactAllUVIndicesWeights':True,'runtimeSeconds':time.monotonic()-start,'clockUTC':time.strftime('%FT%TZ',time.gmtime()),'scope':'one bounded cap source rail radial host clearance and posterior measured four-owner pose-envelope field; no held art fit, all exact source atlas and final native topology/weights preserved'}
(D/'stage/prior-host-repair-receipt.json').write_text(json.dumps(report,indent=2));print('FINAL',report['candidateSHA'],report['capRayDemandMaxMM'],report['posteriorAmpMM'],report['runtimeSeconds'],flush=True)
