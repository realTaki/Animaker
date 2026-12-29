"""Actual held native geometry, proper contact with explicit source-face ambiguity, and visible masks."""
from pathlib import Path
import sys,json,collections,time,math,hashlib
import numpy as np
from scipy.spatial import cKDTree
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
from render_views import Camera,raster
D=Path(__file__).resolve().parent;S=C/'dist/willow/willow-wardrobe.glb';m=PosedGLB(S);s=np.load(D/'private-source-geom.npz');P=s['P'];F=s['I'];ix=s['first'];srcN=len(P);arms={'T':m,'A':PosedGLB(D/'private-A.glb'),'B':PosedGLB(D/'private-B.glb')}
source_topology={'T':{'I':F,'source_ids':np.arange(len(F)),'physical_ids':np.arange(len(P)),'raw_ids':np.arange(len(s['rawP'])),'physical_first':ix}}
for a in 'AB':
 lin=json.loads((D/f'private-{a}-lineage.json').read_text());d=np.load(D/f'private-{a}-native-map.npz');used=d['used_raw'];rawI=d['new_raw_I'];physical=s['rawToPhysical'][used];pids,first,inv=np.unique(physical,return_index=True,return_inverse=True);f=inv[rawI];faceids=d['source_face_ids'];fp=d['physical_source_F'];assert np.array_equal(pids[f],fp)
 source_topology[a]={'I':f,'source_ids':faceids,'physical_ids':pids,'physical_first':first,'raw_ids':used,'source_support':lin['per_face_source_support'],'unchanged_face':np.array_equal(fp,F[faceids]) if False else np.all(fp==F[faceids],axis=1)}
# Exact point-triangle search based on the prior author's Q9/e13 centroid sphere bound.
def pointtri(q,T):
 a,b,c=T.transpose(1,0,2);e=b-a;f=c-a;w=q-a;ee=np.einsum('ij,ij->i',e,e);ff=np.einsum('ij,ij->i',f,f);ef=np.einsum('ij,ij->i',e,f);we=np.einsum('ij,ij->i',w,e);wf=np.einsum('ij,ij->i',w,f);den=ee*ff-ef*ef;valid=den>1e-28
 u=np.divide(we*ff-wf*ef,den,out=np.zeros_like(den),where=valid);v=np.divide(wf*ee-we*ef,den,out=np.zeros_like(den),where=valid);inside=valid&(u>=0)&(v>=0)&(1-u-v>=0);r=w-u[:,None]*e-v[:,None]*f;dist=np.where(inside,np.einsum('ij,ij->i',r,r),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  h=y-x;z=q-x;norm=np.einsum('ij,ij->i',h,h);g=np.divide(np.einsum('ij,ij->i',z,h),norm,out=np.zeros_like(norm),where=norm>1e-28);z-=np.clip(g,0,1)[:,None]*h;dist=np.minimum(dist,np.einsum('ij,ij->i',z,z))
 return float(dist.min())
def nearest(q,P,F):
 t=P[F];c=t.mean(1);rad=float(np.linalg.norm(t-c[:,None,:],axis=2).max());tree=cKDTree(c);ij=tree.query(q,k=min(16,len(c)))[1];out=[]
 for x,ii in zip(q,ij):
  d=math.sqrt(pointtri(x,t[ii]));ids=tree.query_ball_point(x,d+rad+1e-12);assert ids;out.append(math.sqrt(pointtri(x,t[ids])))
 return np.asarray(out)
def sample(P,F,n,seed):
 rng=np.random.default_rng(seed);tri=P[F];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);i=rng.choice(len(F),n,p=area/area.sum())
 u=np.sqrt(rng.random(n));v=rng.random(n);w=np.c_[1-u,u*(1-v),u*v];return np.einsum('ni,nij->nj',w,tri[i])
def surface(T,A,FI,seed):
 q=sample(T,F,650,seed);v=sample(A,FI,650,seed+10000)
 x=np.r_[nearest(q,A,FI),nearest(v,T,F)]*1000
 return {'RMS_mm':float(np.sqrt(np.mean(x*x))),'p95_mm':float(np.quantile(x,.95)),'max_sample_mm':float(x.max()),'samples_each_direction':650}
def contacts(P,FI,parts,legname):
 lo=P.min(0);hi=P.max(0);pairs={'self':exact(P,FI,np.ones(len(FI),bool)).tolist()};ctx=[]
 for pp in parts:
  if pp.name==legname:continue
  if np.any(pp.points.max(0)<lo)or np.any(pp.points.min(0)>hi):continue
  T=pp.points[pp.triangles];b=((T.max(1)>=lo)&(T.min(1)<=hi)).all(1)
  if not b.any():continue
  pair=cross_exact(P,FI,pp.points,pp.triangles,selected_b=b);ctx.append(pp.name)
  if len(pair):pairs[pp.name]=pair.tolist()
 return pairs,ctx
def line_audit(a,original,actual):
 t=source_topology[a];sid=t['source_ids'];same=t['unchanged_face'];supports=[set(x)for x in t['source_support']]
 out={}
 for name in sorted(set(original)|set(actual)):
  base=set(map(tuple,original.get(name,[])));pairs=actual.get(name,[]);cnt=collections.Counter();n=len(pairs)
  # inverted original exact support, no visibility or art interpretation
  by=collections.defaultdict(set)
  for x,y in base:
   by[y].add(x)
   if name=='self':by[x].add(y)
  for x,y in pairs:
   if name=='self':
    origpair=tuple(sorted((int(sid[x]),int(sid[y]))))
    if origpair in base and same[x] and same[y]:cnt['exact_unchanged_source_pair']+=1
    elif any(by[z]&supports[y]for z in supports[x]):cnt['ambiguous_source_support_possible_inherited']+=1
    else:cnt['unsupported_new_source_support_pair']+=1
   else:
    origpair=(int(sid[x]),int(y))
    if origpair in base and same[x]:cnt['exact_unchanged_source_pair']+=1
    elif by[y]&supports[x]:cnt['ambiguous_source_support_possible_inherited']+=1
    else:cnt['unsupported_new_source_support_pair']+=1
  out[name]={'actual_candidate_count':n,'actual_original_count':len(base),**{c:cnt[c]for c in ['exact_unchanged_source_pair','ambiguous_source_support_possible_inherited','unsupported_new_source_support_pair']},'count_nonincrease':n<=len(base)}
 return out
roster=[{'label':'raw_bind','clip':None,'time_s':0.,'raw_bind_only':True},{'label':'native_default','clip':None,'time_s':0.}]+[{'label':x,'clip':x,'time_s':m.clip_length(x)*.37}for x in ['standing','stride','greet','offer']]+[{'label':f'Cloth_turn_{f}','clip':'Cloth turn and rest','time_s':f*m.clip_length('Cloth turn and rest'),'phase':f}for f in [.13,.28,.51,.73,.87]]
out={'scope':'actual source original true native same-role surface; true rest bind separate from native default; candidate endpoints exact. Proper crossings tested other full source scene conservatively by bbox, changed corners classified ambiguous if source support intersects original source pair; no swept or exact correspondence for edited faces.','rows':[]};reads={a:[]for a in arms};cameras=[];raw_contacts=[];t0=time.monotonic()
for k,r in enumerate(roster):
 israw=r.get('raw_bind_only',False);parts={}
 if not israw:
  for a,g in arms.items():parts[a]=g.parts(clip=r['clip'],time=r['time_s'])
 points={}
 for a in arms:
  q=source_topology[a]
  if israw:points[a]=P[q['physical_ids']]
  else:
   native=next(x for x in parts[a]if x.name=='Bare leg r/0');points[a]=native.points[q['physical_first']];reads[a].append(native.points.astype('<f4'))
 if not israw:orig,ctx=contacts(points['T'],F,parts['T'],'Bare leg r/0')
 else:orig={'self':exact(points['T'],F,np.ones(len(F),bool)).tolist()};ctx=[]
 center=(points['T'].min(0)+points['T'].max(0))/2;span=float(max(np.ptp(points['T'],axis=0))*1.2);vrow={**r,'original_proper_counts':{z:len(v)for z,v in orig.items()},'tested_original_context':ctx,'Source_camera_span':span,'arms':{}}
 if not israw:cameras.append({'label':r['label'],'clip':r['clip'],'time':r['time_s'],'center':center.tolist(),'span':span})
 # isolated actual original native target masks; every state same source framing and all four fixed yaw directions
 cams=[Camera(center,span,yaw=y,pitch=0,size=(320,320))for y in [0,90,180,270]];source_mask=[raster(cam(points['T']),F,cam.size,False)[0]>=0 for cam in cams]
 for a in 'AB':
  q=source_topology[a];x=points[a]
  delta=float(np.max(abs(x-points['T'][q['physical_ids']]))*1000)
  if not israw:pairs,ctx=contacts(x,q['I'],parts[a],'Bare leg r/0')
  else:pairs={'self':exact(x,q['I'],np.ones(len(q['I']),bool)).tolist()};ctx=[]
  vol=line_audit(a,orig,pairs);raw_contacts.append({'state':r['label'],'arm':a,'original':orig,'candidate':pairs})
  ious=[]
  for cam,sm in zip(cams,source_mask):
   mm=raster(cam(x),q['I'],cam.size,False)[0]>=0
   ious.append(float((mm&sm).sum()/(mm|sm).sum()))
  vals={**surface(points['T'],x,q['I'],20261229+k),'exact_retained_source_native_max_mm':delta,'actual_isolated_IoU':ious,'actual_min_mask_IoU':min(ious),'actual_contact_by_source_owner':vol,
  'no_unsupported_new_source_support_pair':all(v['unsupported_new_source_support_pair']==0 for v in vol.values()),'no_source_context_count_increase':all(v['count_nonincrease']for v in vol.values()),'actual_candidate_self_proper_pair_count':len(pairs['self']),'test_context_part_names':ctx}
  if not israw:
   org={p.name:p for p in parts['T']};other={p.name:p for p in parts[a]if p.name!='Bare leg r/0'}
   assert set(other)==set(org)-{'Bare leg r/0'}
   vals['unmodified_actual_context_P_I_max_mm']=max(float(np.max(abs(p.points-org[n].points))*1000)for n,p in other.items())
   assert all(np.array_equal(p.triangles,org[n].triangles)for n,p in other.items())
  vrow['arms'][a]=vals
 print(r['label'],[(a,round(vrow['arms'][a]['RMS_mm'],4),vrow['arms'][a]['no_unsupported_new_source_support_pair'],vrow['arms'][a]['no_source_context_count_increase'],vrow['arms'][a]['actual_min_mask_IoU'])for a in 'AB'],flush=True)
 out['rows'].append(vrow)
out['elapsed_s']=time.monotonic()-t0
for a in 'AB':
 rows=[x['arms'][a]for x in out['rows']];held=rows[2:]
 gates={'G1_exact_topology_native_custody_and_retained_pose':all(x['exact_retained_source_native_max_mm']==0 and x.get('unmodified_actual_context_P_I_max_mm',0)==0 for x in rows),
 'G2_rest_and_native_held_surface':rows[0]['RMS_mm']<=1 and all(x['RMS_mm']<=1.5 and x['max_sample_mm']<=4 for x in rows[1:]),
 'G3_isolated_held_mask':all(x['actual_min_mask_IoU']>=.98 for x in rows[1:]),
 'G4_proper_self_and_context_source_support':all(x['actual_candidate_self_proper_pair_count']==0 and x['no_unsupported_new_source_support_pair']and x['no_source_context_count_increase']for x in rows)}
 out.setdefault('arms',{})[a]={'held_mean_surface_RMS_mm':float(np.mean([x['RMS_mm']for x in held])),'raw_bind_surface_RMS_mm':rows[0]['RMS_mm'],'gates_pre_native':gates,'max_native_sample_error_mm':max(x['max_sample_mm']for x in rows[1:]),'ambiguous_pair_occurrences':sum(v['ambiguous_source_support_possible_inherited']for x in rows for v in x['actual_contact_by_source_owner'].values()),'unsupported_pair_occurrences':sum(v['unsupported_new_source_support_pair']for x in rows for v in x['actual_contact_by_source_owner'].values())}
A=out['arms']['A'];B=out['arms']['B']
def count(v):return sum(x['actual_candidate_count']for x in v['actual_contact_by_source_owner'].values())
out['B_comparison']={'C1_held_mean_90percent_and_05mm_gain':B['held_mean_surface_RMS_mm']<=.90*A['held_mean_surface_RMS_mm'] and A['held_mean_surface_RMS_mm']-B['held_mean_surface_RMS_mm']>=.05,'C2_rest_noninferiority':B['raw_bind_surface_RMS_mm']<=A['raw_bind_surface_RMS_mm']+.1,'C3_each_held_noninferiority':all(r['arms']['B']['RMS_mm']<=r['arms']['A']['RMS_mm']+.1 for r in out['rows'][2:]),'C4_no_additional_contact_count_each_state':all(count(r['arms']['B'])<=count(r['arms']['A'])for r in out['rows'])}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-contact-identities.json').write_text(json.dumps(raw_contacts,separators=(',',':'))+'\n');(D/'stock-camera.json').write_text(json.dumps(cameras,indent=2)+'\n');np.savez_compressed(D/'private-stock-read.npz',**{a:np.asarray(z)for a,z in reads.items()})
print(out['arms'],out['B_comparison'],'elapsed',out['elapsed_s'],flush=True)
