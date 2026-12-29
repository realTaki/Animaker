"""Prospective actual native source visibility qualification for known hem peak & valley material rails."""
import sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}');sys.path.insert(0,str(BASE))
from qualify_chart import basis,project,exact_visibility,source_context,S,SPAN,CENTER
a=np.load(BASE/'private-native-source.npz');old=np.load(BASE/'private-chart-fit-input.npz');r=np.load(D/'private-rails.npz');P=a['Skirt_P'];PP,FF,owner=source_context(a)
rings=(3,5,8);phase=np.r_[np.flatnonzero(r['peak']),np.flatnonzero(r['valley'])];labels=np.r_[np.repeat(0,18),np.repeat(1,18)];mark=np.concatenate([r['ring'][j,phase]for j in rings]);assert len(mark)==len(np.unique(mark))==108
views=[(y,0)for y in range(0,360,30)]+[(y,t)for t in (20,-20)for y in range(0,360,60)];cams=np.array([basis(*v)for v in views]);obs=[];vis=[]
for B in cams:
 obs.append(np.round(project(P[mark],B)[:,:2]));vis.append(exact_visibility(PP,FF,owner,P[mark],mark,B))
obs=np.array(obs);vis=np.array(vis);obs[~vis]=np.nan;good=[];pos=[];err=[];rep=[]
for i,j in enumerate(mark):
 k=np.flatnonzero(vis[:,i]);A=np.vstack([np.stack((B[:,0],-B[:,1]))for B in cams[k]])if len(k)else np.zeros((0,3));bb=((obs[k,i]-S/2)*SPAN/S).ravel();ss=np.linalg.svd(A,compute_uv=False) if len(k) else []
 if len(k)<2 or len(ss)<3 or ss[-1]<.35:continue
 p=np.linalg.lstsq(A,bb,rcond=None)[0]+CENTER;rm=float(np.sqrt(np.mean((A@(p-CENTER)-bb)**2))*S/SPAN);e=float(np.linalg.norm(p-P[j])*1000)
 if rm>1.2:continue
 good.append(i);pos.append(p);err.append(e);rep.append({'mark_raw_id':int(j),'ring':rings[i//36],'phase':'peak'if i%36<18 else 'valley','views':len(k),'2d_train_RMS_px':rm,'condition':float(ss[0]/ss[-1]),'evaluator_true_error_mm':e})
good=np.array(good,dtype=int);sel=mark[good];counts=[{'ring':j,'peak':sum(z['ring']==j and z['phase']=='peak'for z in rep),'valley':sum(z['ring']==j and z['phase']=='valley'for z in rep)}for j in rings];new=np.setdiff1d(sel,old['marks']);dup=np.intersect1d(sel,old['marks'])
stats={'proposed_phase_marks':len(mark),'qualified':len(good),'qualified_observations':int(vis[:,good].sum()),'new_qualified_views_only':int(vis[12:,good].sum()),'qualified_by_ring':counts,'unique_new_vs_original':len(new),'overlap_prior_mark_identities':len(dup),'combined_unique_mark_identities':len(np.union1d(sel,old['marks'])),'triang_3d_rmse_mm':float(np.sqrt(np.mean(np.array(err)**2)))if len(err)else None,'triang_max_mm':max(err,default=None),'per_camera_counts':[{'yaw_tilt':list(v),'usable':int(vis[i,good].sum())}for i,v in enumerate(views)],'gate':len(good)>=87 and all(z['peak']>=14 and z['valley']>=14 for z in counts)and max(err,default=999)<=.8,'details':rep}
(D/'phase-mark-qualification.json').write_text(json.dumps(stats,indent=2)+'\n')
np.savez_compressed(D/'private-phase-observations.npz',marks=sel,mark_pos=np.array(pos),observed_xy=obs[:,good],visible=vis[:,good],views=cams,view_labels=np.array(views))
print(json.dumps({k:v for k,v in stats.items()if k not in ('details','per_camera_counts')},indent=2))
