"""Post-only exact native proper-hit witnesses and quantitative source seam localization."""
from pathlib import Path
import sys,json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
D=Path(__file__).resolve().parent;sys.path.insert(0,'${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa')
from posed_glb import PosedGLB
from e27_roster import HELD,NAMES
a=np.load(D/'private-eval-context.npz');d=np.load(D/'private-fit-input.npz');em=np.load(D/'private-eval-map.npz');F=d['F'];rawmap={k:np.load(D/'private'/f'{k}-rawmap.npz')for k in ('source','A','B')};models={k:PosedGLB(D/'private'/f'{k}.glb')for k in rawmap};idx={k:{n:np.unique(rawmap[k][n+'_raw'],return_index=True)[1]for n in NAMES}for k in models}
pairs=np.load(D/'private/held-new-pairs.npz');origB=em['source_band_V'];origC=em['source_context_V'];E=collections.Counter(tuple(sorted((int(i),int(j))))for t in F for i,j in zip(t,np.roll(t,-1)));boundary=np.array([e for e,v in E.items()if v==1]);assert len(boundary)==35
def parts(k,pose):
 return {q.name.split('/')[0]:q.points[idx[k][q.name.split('/')[0]]]for q in models[k].parts(clip=None if pose=='rest'else pose,time=0 if pose=='rest'else 1)}
def hits(A,B,eps=1e-5):
 out=[]
 for U,V in ((A,B),(B,A)):
  e1=V[1]-V[0];e2=V[2]-V[0]
  for j in range(3):
   o=U[j];r=U[(j+1)%3]-o;h=np.cross(r,e2);det=e1@h;sc=np.linalg.norm(r)*np.linalg.norm(e1)*np.linalg.norm(e2)
   if sc<=0 or abs(det)<=sc*1e-9:continue
   inv=1/det;s=o-V[0];u=inv*(s@h);q=np.cross(s,e1);v=inv*(r@q);t=inv*(e2@q)
   if u>eps and v>eps and u+v<1-eps and t>eps and t<1-eps:out.append(o+t*r)
 return np.array(out)
def segment_distance(x,T):
 e=T[:,1]-T[:,0];t=np.clip(np.sum((x-T[:,0])*e,axis=1)/np.maximum(np.sum(e*e,axis=1),1e-15),0,1)
 return float(np.min(np.linalg.norm(T[:,0]+t[:,None]*e-x,axis=1))*1000)
rec=[];p_cache={}
for pose in ('rest',*HELD):
 ref=parts('source',pose);bp=parts('B',pose);p_cache[pose]=(ref,parts('A',pose),bp)
 for n in ('self',*NAMES[1:]):
  for i,j in pairs[f'{pose}_B_{n}']:
   T=bp['StockingBand'][F[i]];U=bp['StockingBand'][F[j]]if n=='self'else bp[n][a[n+'_F'][j]];W=hits(T,U);assert len(W)>0,(pose,n,i,j);w=W.mean(0)
   shared=None
   if n=='SockContext':shared=len(np.intersect1d(origB[F[i]],origC[a[n+'_F'][j]]))
   rec.append({'pose':pose,'owner':n,'pair_local_ids':[int(i),int(j)],'actual_source_band_face_id':int(em['source_band_F'][i]),'context_source_sock_face_id':int(em['source_context_F'][j])if n=='SockContext'else None,'original_shared_native_sock_vertices':shared,'actual_witness_mm':(w*1000).tolist(),'actual_strict_hits':len(W),'distance_to_source_posed_rim_mm':segment_distance(w,ref['StockingBand'][boundary]),'source_matched_face_rest_y_mm':float(a['StockingBand_P'][F[i],1].mean()*1000)})
summary={}
for n in ('self',*NAMES[1:]):
 r=[z for z in rec if z['owner']==n];summary[n]={'occurrences':len(r),'unique_pair_ids':len(set(tuple(z['pair_local_ids'])for z in r)),'source_rim_distance_mm_min_max':[min(z['distance_to_source_posed_rim_mm']for z in r),max(z['distance_to_source_posed_rim_mm']for z in r)]if r else [],'source_rest_face_y_mm_min_max':[min(z['source_matched_face_rest_y_mm']for z in r),max(z['source_matched_face_rest_y_mm']for z in r)]if r else []}
 if n=='SockContext':summary[n]['actual_source_topological_neighbors_shared_vertex_count']={str(k):sum(z['original_shared_native_sock_vertices']==k for z in r)for k in (0,1,2)}
out={'scope':'Strict candidate B proper-edge/triangle intersections independently verified using actual exported native posed vertices; original garment source face IDs from actual topology matching. Body and source stocking intrinsic historical high-knee intersections remain separately in evaluation. Weight difference and offset residual both contribute; not a causal ablation. Source relative gate unchanged.','B':summary,'rows':rec}
(D/'actual-contact-diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
# Actual source/Candidate cut-rim geometry and per-node gaps, no magnified P.
ev=json.loads((D/'evaluation.json').read_text());R=d['rim'];fig=plt.figure(figsize=(14,8.3),layout='constrained');gs=fig.add_gridspec(2,3)
r=next(z for z in ev['states']if z['pose']=='knee70')
ax=fig.add_subplot(gs[0,:2]);ax.plot(np.arange(len(R)),r['A']['rim_errors_mm'],'o-',label='A radial',color='#df4b45',linewidth=1.3);ax.plot(np.arange(len(R)),r['B']['rim_errors_mm'],'o-',label='B native normal',color='#2678bf',linewidth=1.3);ax.axhline(.50,linestyle=':',color='#444');ax.set(xlabel='Actual known body-selected rim row (same source identity)',ylabel='True posed source rim error (mm)',title='Actual native knee70°  |  35 attachment rows');ax.legend()
ax=fig.add_subplot(gs[0,2]);labels=['self','SockContext','SiroinoSotai_PC'];total=ev['summary'];x=np.arange(3);ax.bar(x-.18,[total['A']['new_pairs'][n]for n in labels],width=.36,color='#df4b45',label='A');ax.bar(x+.18,[total['B']['new_pairs'][n]for n in labels],width=.36,color='#2678bf',label='B');ax.set_xticks(x,['self','sock seam','skin']);ax.set_title('Actual source-relative new pair occurrences');ax.legend()
# Deterministically first B actual knee70 seam pair, all actual candidate/source triangle positions, identical common 3D center/scale.
z=next(q for q in rec if q['owner']=='SockContext'and q['pose']=='knee70');i,j=z['pair_local_ids'];ref,ap,bp=p_cache['knee70'];mid=np.array(z['actual_witness_mm']);allT=[]
for q in (ref,ap,bp):allT.extend([q['StockingBand'][F[i]]*1000-mid,q['SockContext'][a['SockContext_F'][j]]*1000-mid])
allT=np.vstack(allT);lo=allT.min(0);hi=allT.max(0);ctr=(lo+hi)/2;rad=max((hi-lo)/2)*1.02
for n,(lab,q)in enumerate(zip(('Original actual source','A radial','B source-normal'),(ref,ap,bp))):
 ax=fig.add_subplot(gs[1,n],projection='3d');t=q['StockingBand'][F[i]]*1000-mid;u=q['SockContext'][a['SockContext_F'][j]]*1000-mid
 ax.add_collection3d(Poly3DCollection([t],facecolor='#5da2d5',edgecolor='#233a54',alpha=.60));ax.add_collection3d(Poly3DCollection([u],facecolor='#da9951',edgecolor='#5b3720',alpha=.60));ax.set_xlim(ctr[0]-rad,ctr[0]+rad);ax.set_ylim(ctr[1]-rad,ctr[1]+rad);ax.set_zlim(ctr[2]-rad,ctr[2]+rad);ax.set_box_aspect((1,1,1));ax.view_init(elev=24,azim=38);ax.set_title(lab+' | same actual face IDs',fontsize=9)
 if n==2:ax.scatter(0,0,0,color='#e5193d',s=70,marker='x',label='Actual B strict hit');ax.legend(fontsize=7,loc='lower center')
 ax.set_xlabel('x mm',fontsize=6);ax.set_ylabel('y mm',fontsize=6);ax.set_zlabel('z mm',fontsize=6);ax.tick_params(labelsize=6)
fig.suptitle('Actual native stocking band: normal offset closely matches real authored shape, free separate attachment still fails\nZoom uses actual unexaggerated geometry, same source-native face pair and common metric local coordinates',fontsize=13);fig.savefig(D/'actual-native-seam-diagnosis.png',dpi=155)
print(json.dumps(summary,indent=2))
