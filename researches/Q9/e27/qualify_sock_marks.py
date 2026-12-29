"""Prospectively fixed close calibrated actual native stocking-visible material marks."""
import numpy as np,sys,json
from pathlib import Path
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_PRIOR_GARMENT_STUDY}');sys.path.insert(0,str(BASE))
import qualify_chart as vislib
vislib.S=1600;vislib.SPAN=.34;vislib.CENTER=np.array([.055,.427,.015])
a=np.load(BASE/'private-native-source.npz');m=np.load(D/'private-evaluator-band-map.npz');P=a['SiroinoSotai_PC_P'];Q=a['Socks_P'];F=a['SiroinoSotai_PC_F'];G=a['Socks_F'];bi=m['body_ids'];socks=m['sock_ids'];known=P[bi];free=np.flatnonzero(~np.isin(bi,m['rim_body_ids']));bname=a['bones'].tolist();joint=a['bind'][[bname.index(n)for n in ('Foot_L','LowerLeg_L','UpperLeg_L')],:3,3];cx=np.interp(known[:,1],joint[:,1],joint[:,0]);cz=np.interp(known[:,1],joint[:,1],joint[:,2]);th=np.arctan2(known[:,2]-cz,known[:,0]-cx)
targets=np.array([[y,(k+.5)*2*np.pi/12-np.pi]for y in (.31,.36,.41,.47,.53)for k in range(12)])
metric=((known[free][None,:,1]-targets[:,None,0])/.05)**2+(((th[free][None,:]-targets[:,None,1]+np.pi)%(2*np.pi)-np.pi)/(.5))**2
ix=np.unique(free[np.argmin(metric,axis=1)]);ids=bi[ix];refid=socks[ix]
cams=np.array([vislib.basis(y)for y in range(0,360,30)]);allP=np.vstack((Q,P));allF=np.vstack((G,F+len(Q)));owner=np.r_[np.zeros(len(G),int),np.ones(len(F),int)]
pts=Q[refid];xy=[];visible=[]
for B in cams:
 xy.append(np.round(vislib.project(pts,B)[:,:2]));visible.append(vislib.exact_visibility(allP,allF,owner,pts,refid,B))
xy=np.array(xy);visible=np.array(visible);xy[~visible]=np.nan;fit=[];good=[];rows=[];err=[]
for i,idx in enumerate(ids):
 inds=np.flatnonzero(visible[:,i]);A=np.vstack([np.stack((B[:,0],-B[:,1]))for B in cams[inds]])if len(inds)else np.zeros((0,3));bb=((xy[inds,i]-vislib.S/2)*vislib.SPAN/vislib.S).ravel();ss=np.linalg.svd(A,compute_uv=False)if len(inds)else []
 if len(inds)<2 or len(ss)<3 or ss[-1]<.35:continue
 p=np.linalg.lstsq(A,bb,rcond=None)[0]+vislib.CENTER;rm=float(np.sqrt(np.mean((A@(p-vislib.CENTER)-bb)**2))*vislib.S/vislib.SPAN);e=float(np.linalg.norm(p-pts[i])*1000)
 if rm>1.2:continue
 fit.append(p);good.append(i);err.append(e);rows.append({'known_body_raw_id':int(idx),'source_visible_camera_count':len(inds),'reprojection_RMS_px':rm,'evaluator_true_3d_error_mm':e,'data_condition':float(ss[0]/ss[-1])})
good=np.array(good);fit=np.array(fit);mark=ids[good];gap=np.linalg.norm(fit-P[mark],axis=1)*1000
rep={'proposed_unique_body_identities':len(ids),'qualified_body_identities':len(good),'actual_qualified_2d_visible_marks':int(visible[:,good].sum()),'native_actual_camera_counts':visible[:,good].sum(1).tolist(),'true_evaluator_triang_error_mm_max':max(err,default=None),'true_evaluator_triang_error_mm_RMS':float(np.sqrt(np.mean(np.array(err)**2)))if len(err)else None,'observed_body_to_triangulated_garment_magnitude_mm':{'min':float(gap.min()),'median':float(np.median(gap)),'max':float(gap.max())}if len(gap)else None,'gate':len(good)>=42 and len(good)/len(ids)>=.80 and max(err,default=999)<=.5,'rows':rows,'scope':'Actual 2D projected/occlusion-qualified source markers (oracle material correspondence), known original body and independently visible garment isolated from over-skirt. Candidate mark point data only, original target P no output.'}
(D/'sock-mark-qualification.json').write_text(json.dumps(rep,indent=2)+'\n');np.savez_compressed(D/'private-sock-observations.npz',body_ids=mark,point=fit,visible=visible[:,good],observed_xy=xy[:,good],camera_basis=cams)
print(json.dumps({k:v for k,v in rep.items()if k!='rows'},indent=2))
