"""Actual CC0 native Sick sock qualification; no reconstruction."""
import sys,collections,json,hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}');sys.path.insert(0,'${ANIMAKE_CC0_SOURCE_ROOT}')
from source_census import nested_fbx
from donor_probe import mesh_data,components
S=nested_fbx('Sick_v1.1.zip');assert hashlib.sha256(S['Cloth.fbx']).hexdigest()=='1f52fd73fc994c29ad33bc41f0a7333b480ceb16fcdf313d4a98649e0ee75c79';g=mesh_data(S['Cloth.fbx'])['Socks'];P=g['P'];F=g['F'];cs=components(P,F,False)
c=next(q for q in cs if q['bounds'][0][0]>0)
E=collections.defaultdict(list)
for k in c['rawFaceIndices']:
 f=F[k]
 for i,j in zip(f,np.roll(f,-1)):E[tuple(sorted((int(i),int(j))))].append(k)
bd=[e for e,v in E.items()if len(v)==1];d=collections.defaultdict(list)
for i,j in bd:d[i].append(j);d[j].append(i)
assert len(d)==20 and all(len(q)==2 for q in d.values())
root=min(d);r=[root];last=None
while True:
 nxt=next(i for i in d[r[-1]]if i!=last)
 if nxt==root:break
 last=r[-1];r.append(nxt)
rings=[np.array(r)];seen=set();strips=[];failed=[]
for z in range(40):
 r=rings[-1];nxt=np.full(len(r),-1,int);chosen=[];bad=[]
 for k,(i,j)in enumerate(zip(r,np.roll(r,-1))):
  ix=[z for z in E[tuple(sorted((int(i),int(j))))]if z not in seen]
  if len(ix)!=1:bad.append([k,'new face count',len(ix)]);continue
  z=ix[0];f=F[z]
  if len(f)!=4:bad.append([k,'n-gon',len(f)]);continue
  p=np.flatnonzero(f==i)[0];q=np.flatnonzero(f==j)[0]
  if (p+1)%4==q:ni,nj=f[(p-1)%4],f[(q+1)%4]
  elif (q+1)%4==p:ni,nj=f[(p+1)%4],f[(q-1)%4]
  else:raise RuntimeError('not edge')
  for j,w in ((k,int(ni)),((k+1)%len(r),int(nj))):
   if nxt[j]>=0 and nxt[j]!=w:bad.append([k,'not one-to-one',j])
   nxt[j]=w
  chosen.append(z)
 if bad or len(np.unique(nxt))!=len(r):
  failed=bad;break
 seen.update(chosen);rings.append(nxt);strips.append(chosen)
rings=np.array(rings);strips=np.array(strips);rows=[{'ring':j,'n':len(R),'actual_source_y_mean_mm':float(P[R,1].mean()*1000),'actual_source_y_span_mm':float(np.ptp(P[R,1])*1000),'native_polygons_to_next':len(strips[j])if j<len(strips)else 0}for j,R in enumerate(rings)]
result={'source':{'Cloth.fbx':hashlib.sha256(S['Cloth.fbx']).hexdigest(),'Sick.fbx':hashlib.sha256(S['Sick.fbx']).hexdigest()},'source_owned_components':[{'V':q['rawV'],'T':q['tri'],'loops':q['loops'],'bounds_m':q['bounds'],'nonman':q['nonman']}for q in cs],'selected_positive_X_component':{'V':c['rawV'],'T':c['tri'],'open_boundary_V':len(bd),'physical_nonman':c['nonman']},'native_exact_quad_ring_count':len(rings),'rings':rows,'native_quad_strips':len(strips),'failed_next_support':failed}
(D/'source-sock-qualification.json').write_text(json.dumps(result,indent=2)+'\n');np.savez_compressed(D/'private-sock-ring-roster.npz',rings=rings,strips=strips)
print(json.dumps(result,indent=2))
