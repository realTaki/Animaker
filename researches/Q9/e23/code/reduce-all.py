from pathlib import Path
import os,json,time,hashlib,heapq
import numpy as np
from reducer import run,replay
D=Path(__file__).resolve().parent;PRE=Path(os.environ['ANIMAKE_LOD_PRIVATE_QUALIFICATION']).resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for l in (D/'prereg.sha256').read_text().splitlines():h,p=l.split('  ',1);assert sha(D/p)==h
q=np.load(PRE/'private-native-hair.npz');s=np.load(PRE/'private-features.npz');P=q['P'];F=q['F'];U=q['U'];N=q['N'];W=q['denseW'];M=q['morphP'];labels=q['physical_label'];lv=q['raw_label'];lock=s['lock'].copy();protect=s['protected_faces'].copy();ears=np.isin(labels,[6,7]);lock[F[ears].ravel()]=True;protect|=ears
assert len(F)==10945 and ears.sum()==1056
masses=sorted(set(labels));paths={k:{}for k in 'AB'};records={k:{}for k in 'AB'};stage=time.monotonic()
for k in 'AB':
 for i in masses:
  fi=np.where(labels==i)[0];f=F[fi];u,rv=np.unique(f,return_inverse=True);fl=rv.reshape(-1,3)
  cap=0 if i in [6,7]else int(.65*len(f)/2)
  h,idx,ff,c,secs=run(P[u],fl,U[u],N[u],W[u],M[:,u],lock[u],s['salience'][u],k=='B',cap)
  a,b=replay(fl,h,len(h));assert np.array_equal(a,idx) and np.array_equal(b,ff);paths[k][int(i)]={'hist':h,'u':u,'fl':fl,'fi':fi};records[k][int(i)]={'original_T':len(f),'capacity_collapses':len(h),'cap':cap,'engine_wall_seconds':secs,'guard_counts':c};print(k,i,len(f),len(h),round(secs,3),flush=True)
 Ncap=sum(len(v['hist'])for v in paths[k].values());assert Ncap>=1472,(k,Ncap)
# uniform baseline allocation with actual guard capacity, largest deficit to original reducible proportion. 
T=1472;ideal={i:T*records['A'][i]['original_T']/9889 if i not in [6,7]else 0. for i in masses};a={i:0 for i in masses}
for _ in range(T):
 elig=[i for i in masses if a[i]<records['A'][i]['capacity_collapses']];i=max(elig,key=lambda i:(ideal[i]-a[i],-i));a[i]+=1
# B actual independent progressive endpoints merged by current next source-aware cost; same exact total.
b={i:0 for i in masses};Q=[]
for i,v in paths['B'].items():
 if v['hist']:heapq.heappush(Q,(v['hist'][0][2],i,0))
for _ in range(T):
 c,i,j=heapq.heappop(Q);assert b[i]==j;b[i]+=1
 h=paths['B'][i]['hist']
 if j+1<len(h):heapq.heappush(Q,(h[j+1][2],i,j+1))
alloc={'A':a,'B':b};(D/'candidate-private').mkdir(exist_ok=True)
for k in 'AB':
 ff=[];ids=[];hh=[];out={}
 for i in masses:
  v=paths[k][i];count=alloc[k][i];ix,f=replay(v['fl'],v['hist'],count);ff.append(v['u'][f]);ids.extend(v['fi'][ix]);hh.extend([[int(i),int(v['u'][p]),int(v['u'][q]),float(c)]for p,q,c in v['hist']]);out[int(i)]={'selected_collapses':count,'target_T':len(f),'ideal_uniform_collapses':float(ideal[i])}
 f=np.vstack(ff);ids=np.array(ids);o=np.argsort(ids);f=f[o];ids=ids[o];assert len(f)==8001 and len(np.unique(f))>0
 source_map={int(i):j for j,i in enumerate(ids)};assert all(int(i)in source_map for i in np.where(protect)[0]);assert np.array_equal(f[[source_map[int(i)]for i in np.where(protect)[0]]],F[protect]);assert np.isin(np.where(lock)[0],np.unique(f)).all()
 np.savez_compressed(D/f'candidate-private/{k}-selection.npz',F=f,source_face_ids=ids,common_lock=lock,common_protected=protect);(D/f'candidate-private/{k}-all-paths.json').write_text(json.dumps(hh));records[k]['allocation']=out;records[k]['selected_T']=len(f);records[k]['used_raw_V']=len(np.unique(f));records[k]['source_face_lineage_exact']=True
(D/'reduction-result.json').write_text(json.dumps({'target':8001,'source_T':10945,'common_protected_ear_T':1056,'common_lock_vertices':int(lock.sum()),'source_eligible_T':9889,'target_eligible_T':6945,'arms':records,'total_pathwall_seconds':time.monotonic()-stage},indent=2))
print('DONE',len(F),'to',8001,records['A']['used_raw_V'],records['B']['used_raw_V'],time.monotonic()-stage,flush=True)
