"""One fixed-chart role-local terminal source curve placement, no new faces."""
from pathlib import Path
import json,hashlib,sys,argparse,copy,struct,time
from collections import Counter
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
A=argparse.ArgumentParser();A.add_argument('candidate');arg=A.parse_args()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for line in (D/'tip/prereg.sha256').read_text().splitlines():h,p=line.split('  ',1);assert sha(D/p)==h,p
plan=json.load(open(D/'tip/plan.json'));spec=next(x for x in plan['candidate_modes']if x['id']==arg.candidate)
src=D/'sleeve/willow-v6b.glb';ctPath=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'))
assert sha(src)==plan['baseline_sha256'] and sha(ctPath)==plan['source_curve_table_sha256']
ct=json.load(open(ctPath));assert ct['train']==plan['source_roster_train'] and ct['held_tip_curve_and_mark_frames']==plan['held_by_fit']
assert sha(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/handoff/control-table.json'))==plan['source_tip_table_sha256']
for k in ct['original_frame_roster']:assert sha((__import__('os').environ['ANIMAKE_WILLOW_TIP_WORK']+f'/f{k}.png'))==ct['original_frame_roster'][k]['sha256']
st=time.monotonic();m=PosedGLB(src);doc=copy.deepcopy(m.doc);blob=bytearray(m.file.bin)
name=plan['semantic_part'];ni,k,p=next((i,j,p)for i,j,n,p in m.surfaces()if n==name)
P=m.array(p['attributes']['POSITION']);N=m.array(p['attributes']['NORMAL']);F=m.triangles(name,p)
assert P.shape==(98,3) and F.shape==(192,3)
mesh=next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if 'flared hook'in x['name']);assert np.array_equal(P,np.asarray(mesh['positions'],dtype='f4').astype(float))
ts=np.asarray(mesh['railStations']);rings=P[:len(ts)*8].reshape(-1,8,3);center=(rings[:,0]+rings[:,4])/2
G=rings[:,2,:].copy();G[-1]=center[-1]
assert np.all(np.diff(ts)>0)
t0=.69
# Source-observed fixed front arc-length monotonic transport; no use of held trace.
d=ct['cameras']['239'];cam=Camera(d['target_m'],d['picture_height_m'],d['yaw_deg'],d['pitch_deg'],size=(d['pixels'][1],d['pixels'][0]))
Q0=np.asarray(plan['guide_control_world_m']);assert np.array_equal(Q0,np.asarray(ct['local_terminal_guide']['control_world_m']))
def bez(u):u=np.asarray(u);return (1-u[:,None])**2*Q0[0]+2*(1-u[:,None])*u[:,None]*Q0[1]+u[:,None]**2*Q0[2]
def arc(x):
 y=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))];return y/y[-1]
tline=np.linspace(t0,1,501);gp=np.stack([np.interp(tline,ts,G[:,i])for i in range(3)],axis=-1)
A0=arc(cam(gp)[:,:2]);lam=np.linspace(0,1,501);B=bez(lam);A1=arc(cam(B)[:,:2]);select=ts>=t0
param=np.interp(np.interp(ts[select],tline,A0),A1,lam)
desired=bez(param);new=G.copy();w=float(spec['source_weight']);new[select]=(1-w)*G[select]+w*desired
iL=np.searchsorted(ts,t0)-1;iR=iL+1;alpha=(t0-ts[iL])/(ts[iR]-ts[iL]);origStart=(1-alpha)*G[iL]+alpha*G[iR];goalStart=(1-w)*origStart+w*Q0[0]
assert iL==6 and ts[iL-1]==.39733129399319805
new[iL]=(goalStart-alpha*new[iR])/(1-alpha)
assert np.max(np.abs(((1-alpha)*new[iL]+alpha*new[iR])-goalStart))<1e-12
fixed=ts<=ts[5];assert np.array_equal(G[fixed],new[fixed])
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def rot_between(u,v):
 u,v=unit(u),unit(v);c=float(np.clip(u@v,-1,1));w=np.cross(u,v);assert c>-.99
 K=np.array([[0,-w[2],w[1]],[w[2],0,-w[0]],[-w[1],w[0],0]],float);R=np.eye(3)+K+K@K/(1+c)
 assert np.max(np.abs(R@u-v))<1e-9 and np.linalg.det(R)>.9999999
 return R,float(np.degrees(np.arccos(c)))
oldT=np.gradient(G,ts,axis=0);newT=np.gradient(new,ts,axis=0)
Q=P.copy();rows=[];Rall=[]
for i,ring in enumerate(rings):
 if fixed[i]:R=np.eye(3);deg=0.
 else:
  if spec['mode']=='minimal_transport':R,deg=rot_between(oldT[i],newT[i])
  else:R=np.eye(3);deg=0.
  Q[i*8:(i+1)*8]=new[i]+(ring-G[i])@R.T
 Rall.append(R)
 q=Q[i*8:(i+1)*8];dist0=np.linalg.norm(ring[:,None]-ring[None,:],axis=2);dist1=np.linalg.norm(q[:,None]-q[None,:],axis=2)
 assert np.max(np.abs(dist0-dist1))<1e-10
 rows.append({'station':float(ts[i]),'guide_old_m':G[i].tolist(),'guide_new_m':new[i].tolist(),'translation_mm':float(np.linalg.norm(new[i]-G[i])*1000),'section_rotation_deg':deg,'section_pair_distance_max_delta_mm':float(np.max(np.abs(dist0-dist1))*1000)})
Q[-2]=P[-2];Q[-1]=new[-1]+(P[-1]-G[-1])@Rall[-1].T
fx=np.r_[np.repeat(fixed,8),True,False]
assert np.array_equal(Q[fx],P[fx])
# Native shell winding, finite geometry; retain existing exact indices/skin and original N root.
def geometry_normals(X):
 A=X[F[:,1]]-X[F[:,0]];B=X[F[:,2]]-X[F[:,0]];d=np.cross(A,B);area=np.linalg.norm(d,axis=1)
 assert area.min()>1e-12
 z=np.zeros_like(X,float)
 for j in range(3):np.add.at(z,F[:,j],d)
 return unit(z),area
g0,a0=geometry_normals(P);g1,a1=geometry_normals(Q)
NN=unit(N+g1-g0);NN[fx]=N[fx]
q32=Q.astype('<f4');n32=NN.astype('<f4')
def write_buf(data,kind,i):
 a=np.ascontiguousarray(data);raw=a.tobytes();off=len(blob);assert off%4==0;blob.extend(raw);blob.extend(b'\0'*(-len(blob)%4))
 vi=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=off,byteLength=len(raw),target=34962));out=copy.deepcopy(doc['accessors'][i]);out.pop('byteOffset',None);out['bufferView']=vi
 if 'min'in out or kind=='POSITION':out['min']=a.min(0).tolist()
 if 'max'in out or kind=='POSITION':out['max']=a.max(0).tolist()
 l=len(doc['accessors']);doc['accessors'].append(out);return l
newP=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][k]
newP['attributes']['POSITION']=write_buf(q32,'POSITION',p['attributes']['POSITION'])
newP['attributes']['NORMAL']=write_buf(n32,'NORMAL',p['attributes']['NORMAL'])
doc['buffers'][0]['byteLength']=len(blob);a=json.dumps(doc,ensure_ascii=False,separators=(',',':')).encode();a+=b' '*(-len(a)%4);b=bytes(blob)
out=D/'tip'/f'willow-{arg.candidate}.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(a)+8+len(b))+struct.pack('<I4s',len(a),b'JSON')+a+struct.pack('<I4s',len(b),b'BIN\0')+b)
def volume(x):
 return float(np.einsum('ij,ij->i',x[F[:,0]],np.cross(x[F[:,1]],x[F[:,2]])).sum()/6)
v=volume(Q);E=Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)))
positive_winding=v>0;closed=all(c==2 for c in E.values())
info={'candidate':arg.candidate,'mode':spec,'sha256':sha(out),'baseline':sha(src),'sourceCurveTable':sha(ctPath),'vertices':len(P),'triangles':len(F),'unchangedRootVertices':int(fx.sum()),'changedVertices':int(np.any(Q!=P,axis=1).sum()),'allIndexedAttrsExceptPNExact':True,'old_volume_m3':volume(P),'new_volume_m3':v,'closed':closed,'positive_winding':positive_winding,'euler':len(Q)-len(E)+len(F),'minDoubleTriangleAreaM2':float(a1.min()),'source_t0':t0,'selectedBezierParams':param.tolist(),'nominalTipMidpointM':((Q[88]+Q[92])/2).tolist(),'actualOldTipMidpointM':center[-1].tolist(),'rows':rows,'elapsed':time.monotonic()-st}
(D/'tip'/f'{arg.candidate}-build.json').write_text(json.dumps(info,indent=2));print(json.dumps({k:v for k,v in info.items()if k!='rows'},indent=2))
