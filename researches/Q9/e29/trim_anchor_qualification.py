"""Source-only actual native trim provenance/attachment coordinates and natural anchor strip qualification."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent;CAN=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(CAN/'base/qa'))
from posed_glb import PosedGLB
g=PosedGLB(CAN/'dist/willow/willow-wardrobe.glb');allparts={q.name:q for q in g.parts(clip='Cloth turn and rest',time=0.)};pn='Open mantle panel l/0';p=allparts[pn];N=1188;W=36;F=p.triangles[:2240];assert F.max()<N
P=(p.points[:N]+p.points[N:2*N])*.5;id=np.arange(N);uv=np.stack((id%W/35,id//W/32),axis=1);tri=P[F];uvtri=uv[F];uc=uvtri.mean(1);rad=np.linalg.norm(tri-tri.mean(1)[:,None],axis=2).max(1)
def closest(x,T):
 A=T[:,0];U=T[:,1]-A;V=T[:,2]-A;d=x-A;uu=np.sum(U*U,1);uv=np.sum(U*V,1);vv=np.sum(V*V,1);du=np.sum(d*U,1);dv=np.sum(d*V,1);det=uu*vv-uv*uv;ok=det>1e-25;l=np.divide(du*vv-dv*uv,det,out=np.zeros_like(det),where=ok);m=np.divide(dv*uu-du*uv,det,out=np.zeros_like(det),where=ok);b=np.stack((1-l-m,l,m),1);inside=ok&(b>=0).all(1);B=[];dst=[]
 b0=b.copy();q=np.einsum('vi,vij->vj',b0,T);B.append(b0);dst.append(np.where(inside,np.sum((q-x)**2,1),np.inf))
 for i,j in ((0,1),(1,2),(2,0)):
  q=T[:,i];e=T[:,j]-q;t=np.clip(np.sum((x-q)*e,1)/np.maximum(np.sum(e*e,1),1e-30),0,1);B0=np.zeros((len(T),3));B0[:,i]=1-t;B0[:,j]=t
  B.append(B0);dst.append(np.sum((q+t[:,None]*e-x)**2,1))
 di=np.stack(dst,1);k=np.argmin(di,1);bb=np.stack(B,1)[np.arange(len(T)),k];return np.sqrt(di[np.arange(len(T)),k]),bb
side='l';roster=[f'Mantle facing {side}{j}/0'for j in (0,1)]+[f'Mantle hem {side}/0',f'Broad mantle facing {side}/0']+[f'Falling tail dart {side}{j}/0'for j in range(4)]
dart=[(.16,.06,.57),(.34,.37,.86),(.61,.11,.63),(.83,.51,.94)]
rep={};private={};fig=plt.figure(figsize=(12,5.5),layout='constrained');ax=fig.add_subplot(121);ax2=fig.add_subplot(122);col=plt.cm.tab10(np.arange(len(roster))/max(1,len(roster)-1))
for j,n in enumerate(roster):
 x=allparts[n].points
 if n=='Mantle facing l0/0':allowed=uc[:,0]<=.08
 elif n=='Mantle facing l1/0':allowed=uc[:,0]>=.92
 elif n=='Mantle hem l/0':allowed=uc[:,1]<=.08
 elif n=='Broad mantle facing l/0':allowed=uc[:,0]<=.16
 else:
  k=int(n.split('dart l')[1].split('/')[0]);f,lo,hi=dart[k];gu=f+.043*np.sin(np.pi*uc[:,1]*1.6+.5*k);allowed=(abs(uc[:,0]-gu)<=.09)&(uc[:,1]>=lo-.05)&(uc[:,1]<=hi+.05)
 ids=np.flatnonzero(allowed);assert len(ids)>0
 face=[];bar=[];dist=[];amb=[];param=[]
 for q in x:
  ds,b=closest(q,tri[ids]);o=int(np.argmin(ds));i=ids[o];w=b[o];uv0=w@uvtri[i];dm=float(ds[o]);other=(np.linalg.norm(uc[ids]-uv0,axis=1)>.08)&(~np.isin(F[ids],F[i]).any(1));gap=float(ds[other].min()-dm)if other.any()else 999.
  face.append(i);bar.append(w);dist.append(dm);amb.append(gap);param.append(uv0)
 face=np.array(face);bar=np.array(bar);dist=np.array(dist);amb=np.array(amb);param=np.array(param);affected=np.any(F[face]//W<16,axis=1)
 rep[n]={'raw_V':len(x),'lower_affected_V':int(affected.sum()),'source_rest_attachment_distance_mm_min_p95_max':np.percentile(dist[affected]*1000,[0,95,100]).tolist()if affected.any()else [],'ambiguous_material_alternative_lt025mm':int((affected&(amb<.00025)).sum()),'lower_expected_uv_min_max':[param[affected].min(0).tolist(),param[affected].max(0).tolist()]if affected.any()else [],'known_generator_owner':True}
 private[n+'_face']=face;private[n+'_bary']=bar;private[n+'_affected']=affected
 ax.scatter(param[affected,0],param[affected,1],s=3,c=[col[j]],label=n.split('/')[0]);ax2.scatter(x[affected,0]*1000,x[affected,1]*1000,s=2,c=[col[j]])
# Actual source grid rails and true lower selection/anchors.
for j in range(17):
 row=np.arange(j*W,(j+1)*W)
 ax.plot(uv[row,0],uv[row,1],color='#aab5bf',linewidth=.35);ax2.plot(P[row,0]*1000,P[row,1]*1000,color='#aab5bf',linewidth=.35)
for j in range(W):
 row=np.arange(j,N,W);row=row[:17];ax.plot(uv[row,0],uv[row,1],color='#aab5bf',linewidth=.35);ax2.plot(P[row,0]*1000,P[row,1]*1000,color='#aab5bf',linewidth=.35)
for j,c in ((16,'#df3554'),(15,'#d9a522'),(14,'#d9a522')):
 row=np.arange(j*W,(j+1)*W);ax.plot(uv[row,0],uv[row,1],color=c,linewidth=2);ax2.plot(P[row,0]*1000,P[row,1]*1000,color=c,linewidth=2)
ax.set(xlim=(-.03,1.03),ylim=(-.03,.55),title='Actual source material coordinates | red hard, gold soft',xlabel='u',ylabel='v');ax.legend(fontsize=6,loc='lower right');ax2.set_aspect('equal');ax2.set(title='Actual source clip0 lower panel + owned trims',xlabel='world x mm',ylabel='world y mm')
fig.suptitle('Actual authored Willow mantle lower-half midsurface and source-owned trim supports\nExisting original topology and clip0 geometry only; no simulated candidate',fontsize=12);fig.savefig(D/'actual-source-cloth-anchor-board.png',dpi=160)
out={'source_grid_V':N,'source_actual_front_triangle_count':len(F),'lower_hard_mid_row':16,'lower_soft_mid_rows':[14,15],'actual_owner_map':rep,'actual_all_affected_raw_trim_V':sum(x['lower_affected_V']for x in rep.values()),'gate':all(x['ambiguous_material_alternative_lt025mm']==0 and (not x['source_rest_attachment_distance_mm_min_p95_max']or x['source_rest_attachment_distance_mm_min_p95_max'][-1]<=15)for x in rep.values()),'scope':'Actual source-known owner from original coat(u,v) generator; semantic-constrained closest actual midsurface triangle and native material UV tested for attachment support, not independent cloth-bond experiment or model fit. No source free motion from future frames read.'}
(D/'trim-anchor-qualification.json').write_text(json.dumps(out,indent=2)+'\n');np.savez_compressed(D/'private-trim-source-map.npz',**private)
print(json.dumps(out,indent=2))
