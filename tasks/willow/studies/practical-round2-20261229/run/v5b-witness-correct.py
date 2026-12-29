"""Actual V4c witness-driven local layer repair. Fixed source x/y or z/y primary
rails, one inferred axis per target. Use exact native neighbor ray intervals on
same physical coordinates, actual head/body/cloth host clearance, and a bounded
smooth station correction. Same native ring roster used for sequential update.
No global transformation and no old groom geometry used as target.
"""
from pathlib import Path
import sys,json,hashlib,time,collections,copy
import numpy as np
from scipy.ndimage import gaussian_filter1d
D=Path(__file__).resolve().parent.parent;R=D/'frozen-kit';sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
stime=time.monotonic();plan=json.loads((D/'run/v5b-adaptive-plan.json').read_text());source=D/'run/spatial-rails-v5.json';data=json.loads(source.read_text())
candidate=D/'run/willow-r2-v5.glb';assert hashlib.sha256(candidate.read_bytes()).hexdigest()==plan['actual_v5_sha256']
W=D/'run/v5-witness/private/rest-visible-actual-witnesses.json';ww=json.loads(W.read_text());groups=ww['groupOrder']
short=lambda n:n.removeprefix('Willow hair v2 | ').removesuffix('/0')
witness={}
for yaw,rows in ww['views'].items():
 for x in rows:
  if 'actualWitnessM' not in x:continue
  g=groups[x['groupIndex']];key=tuple(sorted((short(g['a']),short(g['b']))))
  witness.setdefault(key,{})[x['pairIndex']]=x['actualWitnessM']
meshes={x['name']:x for x in json.loads((D/'run/new-hair-meshes-v5.json').read_text())}
model=PosedGLB(candidate);parts=list(model.parts());native={short(p.name):(p.points.copy(),p.triangles.copy())for p in parts if p.name.startswith('Willow hair v2 | ')}
host=[p for p in parts if not p.name.startswith('Willow hair v2 | ')]
assert len(native)==34 and len(host)==48
locks={l['name']:l for l in data['lock_spatial_rails']}
baseD=json.loads((D/'run/spatial-rails-v4c.json').read_text());base={l['name']:l for l in baseD['lock_spatial_rails']}
baseMesh={m['name']:m for m in json.loads((D/'run/new-hair-meshes-v4c.json').read_text())}
baseModel=PosedGLB(D/'run/willow-r2-v4c.glb')
baseNative={short(p.name):(p.points.copy(),p.triangles.copy())for p in baseModel.parts()if p.name.startswith('Willow hair v2 | ')}
for n in plan['reverts']:
 l=locks[n];l['left']=copy.deepcopy(base[n]['left']);l['right']=copy.deepcopy(base[n]['right']);l['v5b_exact_revert_to_v4c']=True
 native[n]=baseNative[n];meshes[n]=baseMesh[n]
# Restore only upper crown portion of previous broad inner S-lock correction;
# keep lower measured improvement. Source primary x/y rails remain exact.
partial=plan['partial_restore'];n=partial['target'];l=locks[n];A=np.asarray(l['left']);B=np.asarray(l['right']);baseA=np.asarray(base[n]['left']);baseB=np.asarray(base[n]['right'])
y=(A[:,1]+B[:,1])/2;t=np.asarray(l['stations'])
f=np.clip((y-partial['only_crown_world_y_min'])/(partial['full_restore_world_y']-partial['only_crown_world_y_min']),0,1);f=f*f*(3-2*f)
Delt=(baseA[:,2]-A[:,2])*f
A[:,2]+=Delt;B[:,2]+=Delt;l['left']=A.tolist();l['right']=B.tolist();l['v5b_partial_restore_delta_m']=Delt.tolist()
P,F=native[n];m=meshes[n];rows=len(m['railStations']);width=(len(P)-2)//rows;ss=np.interp(m['railStations'],t,Delt);P=P.copy()
for j,x in enumerate(ss):P[j*width:(j+1)*width,2]+=x
P[-2,2]+=ss[0];P[-1,2]+=ss[-1];native[n]=(P,F)

# Same actual ray intersection in orthographic source gauge as prior support;
# native neighbor geometry is queried, not inferred from its centroid.
class RayTable:
 def __init__(self,tri,axis):
  self.axis=axis;self.paxis=[i for i in range(3)if i!=axis];self.tri=np.asarray(tri,float)
  p=self.tri[:,:,self.paxis];self.lo=p.min(1);self.hi=p.max(1);self.a=p[:,0];self.e=p[:,1]-self.a;self.f=p[:,2]-self.a;self.det=self.e[:,0]*self.f[:,1]-self.e[:,1]*self.f[:,0]
 def interval(self,q):
  q=np.asarray(q);ids=np.where(((self.lo-1e-9<=q)&(self.hi+1e-9>=q)).all(1)&(abs(self.det)>1e-16))[0]
  if not len(ids):return None
  d=q-self.a[ids];e=self.e[ids];f=self.f[ids];de=self.det[ids];u=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/de;v=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/de
  hit=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)
  if not hit.any():return None
  z=self.tri[ids[hit],:,self.axis];u,v=u[hit],v[hit];p=z[:,0]+u*(z[:,1]-z[:,0])+v*(z[:,2]-z[:,0])
  return float(p.min()),float(p.max())
# Per-part host intervals avoid aggregating disconnected left/right surfaces.
# Precompute actual projected bounding boxes; query only overlapping host parts.
hosts={a:[RayTable(p.points[p.triangles],a)for p in host]for a in (0,2)}
hostbbox={a:[(t.lo.min(0),t.hi.max(0))for t in hosts[a]]for a in hosts}
def hostintervals(axis,q):
 for t,(lo,hi)in zip(hosts[axis],hostbbox[axis]):
  if np.any(q<lo)or np.any(q>hi):continue
  h=t.interval(q)
  if h is not None:yield h
def mix(a,b,u):return (1-u)*a+u*b
def cross_section(l,A,B,i,u,axis):
 p=mix(A[i],B[i],u)
 # Canonical sampled profile of role roof/back; exact matched across roster
 # used in V4c and V5. Intermediate samples conservative only; native check
 # follows and may reject residual construction or adaptive interpolation.
 major=l['name'].startswith('Rear |');under=l['name'].startswith('Crown underlap |')
 fu=[0,.30,.70,1]if under else [0,.15,.40,.60,.85,1]if major else [0,.18,.5,.82,1]
 pf=[0,.38,.92,1,.79,.36,0]if l['side']=='rear'else [0,.38,.83,1,.86,.38,0]
 fx=[0,.11,.28,.5,.72,.89,1];prof=float(np.interp(u,fu,np.interp(fu,fx,pf)));back=float(np.interp(u,fu,np.interp(fu,[0,.25,.5,.75,1],[0,.72,1,.72,0])))
 ns=float(l['sectionDirections'][i][axis]);f=p[axis]+ns*l['frontHeight'][i]*prof;b=p[axis]-ns*l['backDepth'][i]*back
 return p,min(f,b),max(f,b)
def movement_limit(tlo,thi,hlo,hhi,sign,margin):
 # Conservative only when current target lies outside an occupied host ray
 # interval. If native sheet samples already graze numerical/opaque bounds,
 # don't move into the interval; exact native triangle clearance is primary.
 if thi<=hlo:
  return max(0.,hlo-thi-margin)if sign>0 else float('inf')
 if tlo>=hhi:
  return max(0.,tlo-hhi-margin)if sign<0 else float('inf')
 # Two disjoint triangles may project to an aggregate interval. Actual native
 # V4c hair/host strict0; conservatively abstain in this sampled direction.
 return 0.
actions=[]
for act in plan['actions']:
 n=act['target'];l=locks[n];A=np.asarray(l['left'],float);B=np.asarray(l['right'],float);t=np.asarray(l['stations']);axis=act['axis'];sign=act['sign'];cap=act['cap_m'];pax=[i for i in range(3)if i!=axis]
 assert all(abs(v[axis])>.99 for v in l['sectionDirections']),n
 neigh=[]
 for b in act['neighbors']:
  ws=witness.get(tuple(sorted((n,b))),{})
  if not ws:continue
  pp,ff=native[b];v=np.asarray(list(ws.values()),float)
  neigh.append((b,RayTable(pp[ff],axis),v,v[:,pax]))
 if not neigh:
  actions.append({**act,'observed_exposed_witnesses':0,'applied_max_m':0.,'status':'no exposed witness'});continue
 req=np.zeros(len(t));caps=np.full(len(t),cap);qcount=np.zeros(len(t),int);qhost=np.zeros(len(t),int)
 # Only actual visible witness support in the primary plane plus a bounded
 # 16mm blend. Do not enforce arbitrary relative order on all overlap.
 for i,(a,b)in enumerate(zip(A,B)):
  y0=min(a[1],b[1]);y1=max(a[1],b[1])
  selected=[q for q in neigh if y1>=q[2][:,1].min()-.014 and y0<=q[2][:,1].max()+.014]
  if not selected:continue
  for u in np.linspace(.0,1.,13):
   p,tlo,thi=cross_section(l,A,B,i,u,axis);q=p[pax]
   for key,table,full,projected in selected:
    # Crossing witnesses local to source projected rail support.
    if np.min(np.linalg.norm(projected-q,axis=1))>.018:continue
    v=table.interval(q)
    if v is None:continue
    lo,hi=v
    # Only actual overlapping/grazing interval near witness. If currently
    # separate on the opposite side, don't flip it globally.
    if thi<lo-.0018 or tlo>hi+.0018:continue
    delta=hi+plan['clearance_m']-tlo if sign>0 else thi-(lo-plan['clearance_m'])
    if delta>0:req[i]=max(req[i],delta);qcount[i]+=1
 # Smooth one-dimensional local envelope along named lock arc length.
 ctr=(A+B)*.5;arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))]
 env=np.max(req[None,:]*np.exp(-((arc[:,None]-arc[None,:])/.016)**2),axis=1)
 env=np.minimum(cap,np.maximum(.94*env,gaussian_filter1d(env,1.5,mode='nearest')))
 # Host clearance is evaluated at every nonzero corrected row, including
 # smooth transitions. Do not approximate host contact with whole bbox.
 for i in range(len(t)):
  if env[i]<1e-6:continue
  for u in np.linspace(0,1,11):
   p,tlo,thi=cross_section(l,A,B,i,u,axis);q=p[pax]
   for lo,hi in hostintervals(axis,q):
    val=movement_limit(tlo,thi,lo,hi,sign,plan['host_clearance_guard_m'])
    if val<caps[i]:caps[i]=val;qhost[i]+=1
 delta=np.minimum(env,caps);delta[delta<.00004]=0.
 # Keep source primary projection exactly, translate only free depth axis.
 A1=A.copy();B1=B.copy();A1[:,axis]+=sign*delta;B1[:,axis]+=sign*delta
 assert np.array_equal(A[:,pax],A1[:,pax]) and np.array_equal(B[:,pax],B1[:,pax])
 l['left']=A1.tolist();l['right']=B1.tolist();l['v5b_local_axis']=axis;l['v5b_local_sign']=sign;l['v5b_local_depth_delta_m']=delta.tolist()
 l['v5b_local_max_m']=float(delta.max())
 # Update exact same native ring roster for later neighbor actions. Each
 # vertex at one physical shared station receives exactly the same axis shift;
 # caps inherit the corresponding end. P/F unchanged in primary projection.
 P,F=native[n];m=meshes[n];rows=len(m['railStations']);width=(len(P)-2)//rows
 assert len(P)==rows*width+2
 ss=np.interp(np.asarray(m['railStations']),t,sign*delta)
 P=np.array(P,copy=True)
 for j,x in enumerate(ss):P[j*width:(j+1)*width,axis]+=x
 P[-2,axis]+=ss[0];P[-1,axis]+=ss[-1];native[n]=(P,F)
 actions.append({**act,'observed_exposed_witnesses':sum(len(q[2])for q in neigh),'observed_witness_bounds_m':[{ 'neighbor':b,'min':v.min(0).tolist(),'max':v.max(0).tolist(),'count':len(v)}for b,_,v,_ in neigh],
  'rows_with_local_req':int((req>0).sum()),'row_count':len(t),'req_max_m':float(req.max()),'applied_max_m':float(delta.max()),'applied_rows':int((delta>0).sum()),'mean_applied_over_all_rows_m':float(delta.mean()),'rows_limited_by_host':int((caps<env-1e-6).sum()),
  'rows_limited_by_depth_cap':int((req>cap).sum()),'q_samples_require_clearance':int(qcount.sum()),'q_host_bound_updates':int(qhost.sum()),'status':'local bounded shift' if delta.max()>0 else 'host/interval abstention'})
 print(n, 'witness',actions[-1]['observed_exposed_witnesses'],'req/max',round(1000*req.max(),2),round(1000*delta.max(),2),'applied',int((delta>0).sum()),'hostlimited',actions[-1]['rows_limited_by_host'],flush=True)
data['v5b_witness_correction']={'plan_sha256':hashlib.sha256((D/'run/v5b-adaptive-plan.json').read_bytes()).hexdigest(),'prior_spatial_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'v5_actual_witness_sha256':hashlib.sha256(W.read_bytes()).hexdigest(),'actual_primary_source_projections_exact':True,'actions':actions,'elapsed_seconds':time.monotonic()-stime}
(D/'run/spatial-rails-v5b.json').write_text(json.dumps(data,separators=(',',':')))
(D/'run/v5b-layer-correction-receipt.json').write_text(json.dumps(data['v5b_witness_correction'],indent=2))
print('elapsed',time.monotonic()-stime,'changed locks',sum(a.get('applied_max_m',0)>0 for a in actions),flush=True)
