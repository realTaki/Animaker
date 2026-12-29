"""Post-only actual native strict crossing witnesses and source-relative fold localization. No fitting."""
import sys,json
from pathlib import Path
import numpy as np,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}');sys.path.insert(0,str(BASE));from qualify_chart import basis
from phase_roster import HELD
sys.path.insert(0,'${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa')
from posed_glb import PosedGLB
a=np.load(D/'private-native-source.npz');g=np.load(D/'private-rails.npz');F=a['Skirt_F'];P0=a['Skirt_P'];pairs=np.load(D/'private/held-new-pairs.npz')
ring=np.full(len(P0),-1,int)
for i,v in enumerate(g['ring']):ring[v]=i
phase=np.full(len(P0),-1,int)
for v in g['ring']:phase[v]=np.arange(len(v))
def actual_hits(A,B,eps=1e-5):
 pts=[]
 for U,V in ((A,B),(B,A)):
  e1=V[1]-V[0];e2=V[2]-V[0]
  for i in range(3):
   o=U[i];ray=U[(i+1)%3]-o;h=np.cross(ray,e2);det=e1@h;scale=np.linalg.norm(ray)*np.linalg.norm(e1)*np.linalg.norm(e2)
   if scale<=0 or abs(det)<=scale*1e-9:continue
   inv=1/det;s=o-V[0];u=inv*(s@h);q=np.cross(s,e1);v=inv*(ray@q);t=inv*(e2@q)
   if u>eps and v>eps and u+v<1-eps and t>eps and t<1-eps:pts.append(o+t*ray)
 return np.array(pts)
def model_points(k,pose):
 m=PosedGLB(D/'private'/f'{k}.glb');ri=np.load(D/'private'/f'{k}-rawmap.npz')['Skirt_raw'];ix=np.unique(ri,return_index=True)[1]
 return next(q.points[ix]for q in m.parts(clip=pose,time=1)if q.name.split('/')[0]=='Skirt')
def main():
 rows=[];fig,axes=plt.subplots(2,3,figsize=(13.2,8.2),layout='constrained')
 for j,pose in enumerate(('right_back24','mixed_walk_fresh')):
  q=pairs[f'{pose}_B_self'];assert len(q)==5
  p=model_points('B',pose);source=model_points('source',pose);A=model_points('A',pose)
  ws=[]
  for i,k in q:
   W=actual_hits(p[F[i]],p[F[k]]);assert len(W),[pose,i,k];point=W.mean(0);ws.append(point);ids=F[[i,k]].ravel();rr=ring[ids]
   rows.append({'pose':pose,'faces':[int(i),int(k)],'actual_strict_edge_hits':len(W),'posed_witness_mm':(point*1000).tolist(),'original_rest_face_centroid_y_mm':(P0[F[[i,k]]].mean(1)[:,1]*1000).tolist(),'native_hem_ring_ids':np.unique(rr).tolist(),'native_rail_ids':np.unique(phase[ids]).tolist(),'both_faces_wholly_in_traced_region':bool((rr>=0).all())})
  ws=np.array(ws);bad=np.isin(np.arange(len(F)),q.ravel())
  # Three actual posed geometry wire panels, same geometric orientation; red source/A faces denote corresponding B witness face IDs, not their intersections.
  v=basis(82.5 if j==0 else 285,0 if j==0 else -12)
  for ax,k,qP in zip(axes[j],('source','A harmonic','B phase rails'),(source,A,p)):
   z=qP@v;uv=z[:,[0,1]]*1000;color=np.full((len(F),4),[.65,.74,.83,.75]);color[bad]=[.94,.24,.35,.93];order=np.argsort(z[F,2].mean(1));ax.add_collection(PolyCollection(uv[F[order]],facecolors=color[order],edgecolors='#34404a',linewidth=.2));ax.autoscale();ax.set_aspect('equal')
   if k.startswith('B'):
    pt=(ws@v)[:,:2]*1000;ax.scatter(pt[:,0],pt[:,1],c='#ffda28',edgecolors='black',s=28,marker='x',label='Actual strict witnesses');ax.legend(loc='lower right',fontsize=8)
   ax.set_title(f'{pose} | {k}');ax.axis('off')
 fig.suptitle('Actual held native poses: 10 novel B self-pair occurrences (yellow true intersection witnesses)\nRed same physical face IDs in all arms; A and actual source not newly penetrating there.',fontsize=13)
 fig.savefig(D/'actual-new-self-witness.png',dpi=145)
 rec={'scope':'Exact held native strict pair IDs from frozen prior evaluator; actual segment/triangle proper-hit intersections on decoded native B posed geometry. Source/A corresponding faces not claimed intersections. No visibility guarantee from wire projection.','new_pair_occurrences':len(rows),'unique_pair_ids':len(set(tuple(x['faces'])for x in rows)),'all_in_traced_lower_region':sum(x['both_faces_wholly_in_traced_region']for x in rows),'rows':rows,'source_rest_y_mm_range':[min(min(x['original_rest_face_centroid_y_mm'])for x in rows),max(max(x['original_rest_face_centroid_y_mm'])for x in rows)],'native_ring_id_union':sorted(set(i for q in rows for i in q['native_hem_ring_ids']))}
 (D/'post-fold-contact-diagnosis.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k!='rows'},indent=2))
if __name__=='__main__':main()
