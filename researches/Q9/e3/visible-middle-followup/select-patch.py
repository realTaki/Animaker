"""Actual native chart selection from source UV, no candidate fitting."""
import numpy as np,collections,json
from pathlib import Path
D=Path(__file__).resolve().parent;a=np.load(D/'private-sleeve-chart.npz');P=a['P'];F=a['F'];U=a['U'];sf=a['source_faces'];lbl=a['labels'];q=U[sf].mean(1)
# Largest actual outer chart, half angular width; regular central UV band away from native poles.
pick=sf[(lbl==3)&(q[:,1]>=.79)&(q[:,1]<=.92)]
ff=F[pick];uu=U[pick];edges=collections.defaultdict(list)
for i,f in enumerate(ff):
 for a,b in zip(f,np.roll(f,-1)):edges[tuple(sorted((int(a),int(b))))].append(i)
bd=[k for k,x in edges.items()if len(x)==1];A=collections.defaultdict(set)
for a,b in bd:A[a].add(b);A[b].add(a)
v=np.unique(ff);ve=collections.Counter(ff.ravel());corner=[i for i,j in ve.items()if j==1];print('actual pick',len(ff),len(v),'boundary',len(bd),'corners',corner,'nonman',sum(len(x)>2 for x in edges.values()))
uv={int(x):q for f,u in zip(ff,uu)for x,q in zip(f,u)}
# Use four actual degree-one corners ordered by their UV axes, then exact boundary path.
corners=np.array(sorted(corner,key=lambda i:uv[i][0]));assert len(corners)==4
left=sorted(corners[:2],key=lambda i:uv[i][1]);right=sorted(corners[2:],key=lambda i:uv[i][1])
# Grid with lexicographic material axis: row axial U, column angular V. Start low U/low V.
root=left[0];target=right[0];prev=None;cur=root;path=[cur];next0=min(A[cur],key=lambda k:abs(uv[k][1]-uv[cur][1]))
while cur!=target:
 nxt=next0 if prev is None else next(iter(A[cur]-{prev}))
 prev,cur=cur,nxt;path.append(cur);assert len(path)<len(bd)+1
# Each face with known lower edge, advance along angular axis via its unique native adjacent quad.
rows=[path];used=set()
while True:
 row=rows[-1];nxt=[]
 for i,(a,b) in enumerate(zip(row,row[1:])):
  e=tuple(sorted((a,b)));options=[g for g in edges[e]if g not in used]
  if not options:break
  assert len(options)==1
  j=options[0];f=ff[j];used.add(j);k=int(np.where(f==a)[0][0]);t=int(np.where(f==b)[0][0]);other_a=int(f[(k-1)%4]if (k+1)%4==t else f[(k+1)%4]);other_b=int(f[(t+1)%4]if (t-1)%4==k else f[(t-1)%4])
  if i==0:nxt=[other_a,other_b]
  else:assert nxt[-1]==other_a;nxt.append(other_b)
 if len(nxt)==0:break
 assert len(nxt)==len(row);rows.append(nxt)
grid=np.array(rows).T
assert len(used)==len(ff) and len(np.unique(grid))==len(v)
print('true native grid axial/angular',grid.shape,'actual uv range corners',[uv[i].tolist()for i in corners])
g=P[grid];ch=(g[:,0]+g[:,-1])/2;mid=g[:,g.shape[1]//2];err=np.linalg.norm(mid-ch,axis=1)*1000
print('actual center chord mm',np.percentile(err,[0,25,50,75,100]),'angular widths',np.linalg.norm(g[:,-1]-g[:,0],axis=1)*1000)
r={'mesh':'C_armcover native CC0 positive-X outer visible patch','source_face_count':len(ff),'native_vertex_count':len(v),'native_grid_axial_angular':list(grid.shape),'native_boundary_edges':len(bd),'nonmanifold_edges':sum(len(x)>2 for x in edges.values()),'all_source_quads_chart_exact':True,'center_chord_deviation_mm_quantiles':np.percentile(err,[0,25,50,75,100]).tolist(),'source_bounds_mm':(np.stack([g.reshape(-1,3).min(0),g.reshape(-1,3).max(0)])*1000).tolist()}
(D/'patch-qualification.json').write_text(json.dumps(r,indent=2)+'\n');np.savez_compressed(D/'private-patch-grid.npz',grid=grid,source_faces=pick)
