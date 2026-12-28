"""Actual ordinary GLB posed complete triangles. Independent from proxy packet.
Batched conservative broadphase preserves original node and triangle IDs."""
import argparse,json,hashlib,sys,time,resource
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict
from itertools import combinations
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(p,h):assert sha(p)==h,(p,h)
class Pack:
 def __init__(self,p,f):
  self.p=p;self.f=f;self.t=p[f];self.lo=self.t.min(1);self.hi=self.t.max(1);self.min=self.lo.min(0);self.max=self.hi.max(0);self.c=self.t.mean(1);self.r=np.linalg.norm(self.t-self.c[:,None],axis=2).max(1)
 def subset(self,lo,hi):return np.flatnonzero(((self.hi>=lo)&(self.lo<=hi)).all(1))
def exact_pair(a,b,g,selfpair=False):
 """Conservative AABB crop only to omit provably disjoint triangles.
 All output IDs are original. cKDTree full candidate search+same strict predicate."""
 lo=np.maximum(a.min,b.min);hi=np.minimum(a.max,b.max)
 if (lo>hi).any():return np.empty((0,2),np.int32)
 ia=a.subset(lo,hi);ib=b.subset(lo,hi)
 if not len(ia) or not len(ib):return np.empty((0,2),np.int32)
 flip=False
 if not selfpair and len(ia)>len(ib):a,b=b,a;ia,ib=ib,ia;flip=True
 tree=cKDTree(b.c[ib]);rmax=b.r[ib].max();out=[]
 for A in np.array_split(ia,max(1,(len(ia)+383)//384)):
  xyz=tree.query_ball_point(a.c[A],a.r[A]+rmax+1e-12)
  nr=np.array([len(n)for n in xyz],int)
  if not nr.sum():continue
  i=np.repeat(A,nr);j=ib[np.concatenate([np.asarray(n,dtype=int)for n in xyz])]
  valid=((a.hi[i]>=b.lo[j])&(a.lo[i]<=b.hi[j])).all(1)&(np.linalg.norm(a.c[i]-b.c[j],axis=1)<=a.r[i]+b.r[j]+1e-12)
  if selfpair:valid&=(i<j)&~(a.f[i,:,None]==b.f[j,None,:]).any(axis=(1,2))
  i,j=i[valid],j[valid]
  if not len(i):continue
  z=g.penetrating(a.t[i],b.t[j])|g.penetrating(b.t[j],a.t[i])
  if z.any():out.append(np.c_[i[z],j[z]])
 if not out:return np.empty((0,2),np.int32)
 x=np.concatenate(out);x=x[:,::-1] if flip else x
 return x[np.lexsort((x[:,1],x[:,0]))].astype(np.int32)
def classify(a,b):
 if a['id']==b['id']:return 'self'
 if a['kind']=='head' or b['kind']=='head':return 'head'
 if a['kind']=='apparel' or b['kind']=='apparel':return 'apparel'
 if a['kind']=='hairInk' or b['kind']=='hairInk':return 'hair_ink'
 return 'hair_solid'
def ids(x):return set(map(tuple,x.tolist()))
def witnesses(A,B):
 """First actual strict edge-interior intersection; same gate thresholds."""
 for a,b in [(A,B),(B,A)]:
  e=b[1]-b[0];f=b[2]-b[0]
  for k in range(3):
   o=a[k];d=a[(k+1)%3]-o;h=np.cross(d,f);det=e@h;scale=np.linalg.norm(d)*np.linalg.norm(e)*np.linalg.norm(f)
   if scale<=0 or abs(det)<=scale*1e-9:continue
   s=o-b[0];u=(s@h)/det;q=np.cross(s,e);v=d@q/det;t=f@q/det;eps=1e-5
   if u>eps and v>eps and u+v<1-eps and eps<t<1-eps:return o+t*d
 raise RuntimeError('strict witness not recovered')
def visibility(positions,packs,selected,meta,yaws):
 if not len(selected):return []
 sample=selected[np.unique(np.linspace(0,len(selected)-1,min(256,len(selected))).astype(int))]
 w=np.array([witnesses(packs[a].t[i],packs[b].t[j]) for a,b,i,j in sample])
 tri=np.concatenate([p.t for p in packs.values()])
 out=[]
 for a in np.deg2rad(yaws):
  r=np.array([np.cos(a),0,-np.sin(a)]);up=np.array([0,1,0]);near=np.array([np.sin(a),0,np.cos(a)])
  t=tri@np.stack([r,up,near]).T;xy=t[:,:,:2];c=xy.mean(1);rad=np.linalg.norm(xy-c[:,None],axis=2).max(1);tree=cKDTree(c);maxr=rad.max();lo=xy.min(1);hi=xy.max(1)
  W=w@np.stack([r,up,near]).T;depths=[]
  for x,y,z in W:
   q=np.asarray(tree.query_ball_point([x,y],maxr+1e-12),int);q=q[((lo[q]<=[x,y])&(hi[q]>=[x,y])).all(1)]
   if not len(q):depths.append(float('inf'));continue
   q=q[np.linalg.norm(c[q]-[x,y],axis=1)<=rad[q]+1e-12];A,B,C=t[q].transpose(1,0,2)
   den=(B[:,1]-C[:,1])*(A[:,0]-C[:,0])+(C[:,0]-B[:,0])*(A[:,1]-C[:,1]);valid=np.abs(den)>1e-15
   u=np.divide((B[:,1]-C[:,1])*(x-C[:,0])+(C[:,0]-B[:,0])*(y-C[:,1]),den,out=np.zeros(len(q)),where=valid)
   v=np.divide((C[:,1]-A[:,1])*(x-C[:,0])+(A[:,0]-C[:,0])*(y-C[:,1]),den,out=np.zeros(len(q)),where=valid)
   valid&=(u>=-1e-9)&(v>=-1e-9)&(1-u-v>=-1e-9)
   Z=u*A[:,2]+v*B[:,2]+(1-u-v)*C[:,2];depths.append(float(max(Z[valid])-z) if valid.any() else float('inf'))
  d=np.array(depths);out.append({'yaw_deg':float(np.rad2deg(a)),'sampled':len(d),'rays_resolved':int(np.isfinite(d).sum()),'within_2mm':int((np.abs(d)<=.002).sum()),'positive_depth_occluded_over_2mm':int((d>.002).sum()),'median_positive_depth_mm':float(np.median(d[np.isfinite(d)])*1000)if np.isfinite(d).any()else None})
 return out
def main():
 p=argparse.ArgumentParser()
 for n in ['config','fit','readback','strict-gate','out']:p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();a.out.mkdir();start=time.monotonic();cfg=json.loads(a.config.read_text());check(a.strict_gate,cfg['source_files']['base/qa/strict_crossing_gate.py']);sys.path.insert(0,str(a.strict_gate.parent));import strict_crossing_gate as g
 rec=json.loads((a.readback/'readback.json').read_text());freeze=json.loads((a.fit/'freeze.json').read_text());check(a.fit/'freeze.json',rec['candidate_freeze_sha256']);check(a.readback/'mesh-contract.json',rec['mesh_contract_sha256'])
 contract=json.loads((a.readback/'mesh-contract.json').read_text());met=contract['meshes'];M={m['id']:m for m in met};affected=[m['id']for m in met if m['affected']];assert len(affected)>17
 f=np.fromfile(a.readback/'indices.u32','<u4').reshape(-1,3);uv=np.fromfile(a.readback/'uv.f32','<f4').reshape(-1,2);hm=np.fromfile(a.readback/'headonly.u8','u1').astype(bool)
 check(a.readback/'indices.u32',contract['F_sha256']);check(a.readback/'uv.f32',contract['UV_sha256']);check(a.readback/'headonly.u8',contract['headmask_sha256'])
 Fs={m['id']:f[m['fstart']:m['fstart']+m['T']]for m in met};UV={m['id']:uv[m['vstart']:m['vstart']+m['V']]for m in met};free={m['id']:(UV[m['id']][Fs[m['id']],1]>=.42-1e-8).all(1)for m in met if m['kind']=='dynamicSolid'}
 assert len(free)==17
 pairs=[(x['id'],y['id'])for x,y in combinations(met,2)if x['affected']or y['affected']]
 selfpairs=[(i,i)for i in affected];pairlist=pairs+selfpairs
 kinds={pair:classify(M[pair[0]],M[pair[1]])for pair in pairlist}
 hmt=hm.copy();hmt[:]=False
 for m in met:
  if m['affected']:
   sl=slice(m['vstart'],m['vstart']+m['V']);hmt[sl]=hm[sl]
 assert hmt.sum()>0
 read={(r['id'],r['arm']):r for r in rec['rows']};allrows=[];vis={};seen={};motion=[];allPrimary={'A':0,'B':0};maxrest=0;newby={'head':0,'apparel':0,'self':0};maxpin=0;maxlen=0;minamp=1.;settle=0
 for con in freeze['conditions']:
  cid=con['id'];per={}
  for arm in ['A','B']:
   r=read[cid,arm];assert r['geometry_material_and_other_clip_bytes_exact'] and r['only_selected_A_B_bytes_changed'];check(a.readback/r['trajectory_file'],r['trajectory_sha256'])
   tr=json.loads((a.readback/r['trajectory_file']).read_text());per[arm]=tr
  tA=np.array([x['tips']for x in per['A']['frames']]);tB=np.array([x['tips']for x in per['B']['frames']]);lA=np.array([x['lengths']for x in per['A']['frames']]);lB=np.array([x['lengths']for x in per['B']['frames']]);
  ampA=np.linalg.norm(tA-tA[0],axis=2).max(0);ampB=np.linalg.norm(tB-tB[0],axis=2).max(0);active=ampA>=.001;ratio=ampB[active]/ampA[active];assert active.sum()>0
  thislen=float(np.max(np.abs(lA-lB)));maxlen=max(maxlen,thislen,per['A']['max_internal_length_drift_m'],per['B']['max_internal_length_drift_m']);minamp=min(minamp,float(ratio.min()))
  settled=np.linalg.norm(tB[-1]-tA[-1],axis=1);settle=max(settle,float(settled.max()))if con['wind']==0 else settle
  motion.append({'id':cid,'wind':con['wind'],'tip_names':per['A']['tip_names'],'A_peak_mm':(ampA*1000).tolist(),'B_peak_mm':(ampB*1000).tolist(),'active_count':int(active.sum()),'min_peak_ratio':float(ratio.min()),'max_joint_length_diff_mm':thislen*1000,'final_tip_delta_mm':(settled*1000).tolist(),'all_native_runtime_deterministic':con['exact_deterministic_replay']})
  for k in [0,*cfg['held_frame_30hz'],150]:
   arms={};Ps={}
   for arm in ['A','B']:
    r=read[cid,arm];d=next(x for x in r['frames']if x['k']==k);check(a.readback/d['file'],d['sha256']);P=np.fromfile(a.readback/d['file'],'<f8').reshape(-1,3);assert P.shape==(contract['V'],3)and np.isfinite(P).all();Ps[arm]=P
    pack={m['id']:Pack(P[m['vstart']:m['vstart']+m['V']],Fs[m['id']])for m in met}
    selected=[];summary=defaultdict(int);freeCounts={};allFree=[];partCounts=[];pairchecks=0
    for i,j in pairlist:
     x=exact_pair(pack[i],pack[j],g,selfpair=i==j);pairchecks+=1
     if not len(x):continue
     v=np.c_[np.full(len(x),i,np.int32),np.full(len(x),j,np.int32),x].astype(np.int32);selected.append(v)
     kind=kinds[i,j];summary[kind]+=len(x)
     fc=0
     if i!=j and i in free and j in free:
      ww=free[i][x[:,0]]&free[j][x[:,1]];fc=int(ww.sum());freeCounts[(i,j)]=fc;allFree.append(v[ww]);summary['free_hair']+=fc
     partCounts.append({'i':i,'j':j,'kind':kind,'count':len(x),'free_count':fc})
    x=np.concatenate(selected)if selected else np.empty((0,4),np.int32);ff=np.concatenate(allFree)if allFree else np.empty((0,4),np.int32)
    fname=f'{cid}-{arm}-f{k:03d}-pairs.npz';np.savez_compressed(a.out/fname,pairs=x,free=ff)
    if k==0:seen[cid,arm]={'x':ids(x),'freeCounts':freeCounts}
    rp=seen[cid,arm]
    present=ids(x);new=present-rp['x'];newFree=ids(ff)-rp['x']
    primary=sum(max(0,v-rp['freeCounts'].get(ij,0))for ij,v in freeCounts.items())if k in cfg['held_frame_30hz'] else 0;allPrimary[arm]+=primary
    arms[arm]={'id':cid,'wind':con['wind'],'arm':arm,'k':k,'raw_categories':{c:int(summary[c])for c in ['self','head','apparel','hair_solid','hair_ink','free_hair']},'per_part':partCounts,'raw_new_pairs_vs_rest':len(new),'new_free_pairs_vs_rest':len(newFree),'primary_dynamic_free_excess':primary,'complete_mesh_pair_checks':pairchecks,'pair_file':fname,'pair_file_sha256':sha(a.out/fname),'present':present}
    if cid=='z0'and k==46:vis[arm]=visibility(P,pack,ff,M,cfg['figure']['yaw_deg'])
   diff=np.linalg.norm(Ps['B']-Ps['A'],axis=1);pin=float(diff[hmt].max());maxpin=max(maxpin,pin);rdelta=float(diff.max())if k==0 else 0;maxrest=max(maxrest,rdelta)
   new=arms['B']['present']-arms['A']['present'];lost=arms['A']['present']-arms['B']['present'];counts=defaultdict(int);lostCounts=defaultdict(int)
   for i,j,_,_ in new:counts[kinds[i,j]]+=1
   for i,j,_,_ in lost:lostCounts[kinds[i,j]]+=1
   if k!=0:
    for z in newby:newby[z]+=counts[z]
   for arm in ['A','B']:del arms[arm]['present']
   allrows.append({'id':cid,'wind':con['wind'],'k':k,'A':arms['A'],'B':arms['B'],'B_new_exact_pairs_vs_A':dict(counts),'B_lost_exact_pairs_vs_A':dict(lostCounts),'pin_delta_mm':pin*1000,'max_point_delta_mm':float(diff.max()*1000)})
   print(cid,k,'A/B free',arms['A']['raw_categories']['free_hair'],arms['B']['raw_categories']['free_hair'],'added',dict(counts),'elapsed',round(time.monotonic()-start,1),flush=True)
 t=cfg['gates'];a0=allPrimary['A'];b0=allPrimary['B'];ratio=(a0-b0)/a0 if a0 else None;gates=[]
 def gate(n,ok,x):gates.append({'name':n,'pass':bool(ok),'value':x})
 gate('Informative dynamic baseline excess',a0>=t['primary_min_baseline_excess'],a0)
 gate('At least 20% reduction of primary positive dynamic free-hair excess',a0>=t['primary_min_baseline_excess'] and ratio>=t['minimum_relative_excess_reduction'],ratio)
 for z in newby:gate('No B-added '+z+' exact strict pair at observed non-rest states',newby[z]==0,newby[z])
 gate('Frame zero complete actual point invariance',maxrest<=t['rest_max_m'],maxrest)
 gate('Head-only affected root vertices pinned',maxpin<=t['pin_max_m'],maxpin)
 gate('Actual chain lengths retained',maxlen<=t['length_max_m'],maxlen)
 gate('All active actual tips retain 85% peak motion',minamp>=t['minimum_tip_excursion_ratio'],minamp)
 gate('Still-air final tip difference at most 1mm',settle<=t['settled_max_m'],settle)
 gate('Every actual ordinary byte outside selected A/B motion tracks exact',all(r['geometry_material_and_other_clip_bytes_exact'] and r['only_selected_A_B_bytes_changed'] for r in rec['rows']),True)
 gate('All native runtime full-sequence repeated export bytes exact',all(c['exact_deterministic_replay']for c in freeze['conditions']),True)
 out={'source_sha256':rec['source_sha256'],'fit_freeze_sha256':sha(a.fit/'freeze.json'),'readback_sha256':sha(a.readback/'readback.json'),'actual_meshes':len(met),'actual_vertices':contract['V'],'actual_triangles':contract['T'],'actual_affected_meshes':len(affected),'whole_actual_pair_roster':len(pairlist),'primary_positive_free_excess':allPrimary,'relative_reduction':ratio,'B_added_critical_exact_pairs':newby,'motion':motion,'rows':allrows,'near_visible_witness_sample':vis,'gates':gates,'passed':sum(x['pass']for x in gates),'total':len(gates),'decision':'pass'if all(x['pass']for x in gates)else 'reject','evaluation_seconds':time.monotonic()-start,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 (a.out/'result.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print('FINAL',out['decision'],out['passed'],out['total'],'primary',allPrimary,ratio,flush=True)
if __name__=='__main__':main()
