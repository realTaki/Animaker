"""Source-free support and actual estimated-order observation packet; never loads native depths/meshes."""
from pathlib import Path
import sys,json,hashlib,collections,os
import numpy as np
H=Path(__file__).resolve().parent;D=Path(os.environ['ANIMAKE_D_REPLAY']).resolve(strict=True);C=Path(os.environ['ANIMAKE_C_REPLAY']).resolve(strict=True);CR=Path(os.environ['ANIMAKE_C_REPORT']).resolve(strict=True);E=Path(os.environ['ANIMAKE_E16_REPLAY']).resolve(strict=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=json.loads((E/'train/camera.json').read_text());K=cfg['K'];N=128;span=cfg['span_m'];a=np.load(D/'prepared/safe-visible-mask.npz',allow_pickle=False);ds=json.loads((D/'prepared/receipt.json').read_text());assert sha(D/'prepared/safe-visible-mask.npz')==ds['safe_mask_sha256'];m=a['mask'];lab=a['labels'];safe=a['safe_target'];assert safe.sum()==640
# Only parser of saved C estimate, not qualifier, never read any native depth array.
sys.path.insert(0,str(C));import qualify as cq;assert sha(CR/'ai-depth-sheet.png')=='59019ce9dd4a8027ee4b89060bdc82a3269157291d804038fd655f5f194358e3';_,_,CP,_,_=cq.parse(CR/'ai-depth-sheet.png');raw=json.loads((D/'inference/inference-receipt.json').read_text());DP=[]
for i,row in enumerate(raw['rows'],1):
 f=D/'inference'/f'depth-{i}.npz';assert sha(f)==row['output_sha256'];DP.append(np.load(f,allow_pickle=False)['relative_depth'])
DP=np.array(DP);views=cfg['train_views'];target=np.asarray(cfg['target_m']);px=span/N

def project(P,c):
 q=(P-np.asarray(c['target_m']))@np.asarray(c['axes_right_up_back']).T;return np.c_[N/2+q[:,0]/px,N/2-q[:,1]/px,q[:,2]]
g=(np.arange(N)+.5)/N-.5;P=np.stack(np.meshgrid(g,g,g,indexing='ij'),-1).reshape(-1,3)*span+target;flat=np.arange(len(P))
for i,c in enumerate(views):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);v=(x>=0)&(x<N)&(y>=0)&(y<N);keep=np.zeros(len(P),bool);keep[v]=m[i,y[v],x[v]];P=P[keep];flat=flat[keep]
assert len(P)>0;votes=np.zeros((len(P),K+2),np.int16);look=[];depp=[]
for i,c in enumerate(views):
 q=project(P,c);x=np.floor(q[:,0]).astype(int);y=np.floor(q[:,1]).astype(int);pix=y*N+x;order=np.lexsort((flat,-q[:,2],pix));ix=order[np.r_[True,np.diff(pix[order])!=0]];hit=np.full((N,N),-1,np.int32);hit[y[ix],x[ix]]=ix;d=np.full((N,N),np.nan);d[y[ix],x[ix]]=q[ix,2];look.append(hit);depp.append(d);l=lab[i,y[ix],x[ix]];ok=(l==K+1)|safe[i,y[ix],x[ix]];np.add.at(votes,(ix[ok],l[ok]),1)
look=np.array(look);proxy=np.array(depp);mode=np.argmax(votes,axis=1);sel=np.flatnonzero((mode>=1)&(mode<=K));P0=P[sel];L=mode[sel].astype(np.uint8);assert len(P0)>0;ref=np.full(len(P),-1,np.int32);ref[sel]=np.arange(len(sel));tlookup=np.full_like(look,-1);v=look>=0;tlookup[v]=ref[look[v]]
obs=[]
for i in range(6):
 ok=safe[i]&(tlookup[i]>=0);yy,xx=np.nonzero(ok);ii=tlookup[i,yy,xx];ok2=L[ii]==lab[i,yy,xx];obs.extend([(int(p),i,int(y),int(x))for p,y,x in zip(ii[ok2],yy[ok2],xx[ok2])]);
obs=np.array(obs,np.int32);assert set(obs[:,0])==set(range(len(P0)));match_grid=np.full_like(look,-1)
for p,i,y,x in obs:match_grid[i,y,x]=p
SAME=[(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0),(2,2),(2,-2),(0,3),(3,0)];NEAR=sorted((y,x)for y in range(-2,3)for x in range(-2,3)if 0<abs(y)+abs(x)<=2);cp=[];dp=[];threshold=[]
for i in range(6):
 v=CP[i][m[i]&np.isfinite(CP[i])];raw=DP[i][m[i]&np.isfinite(DP[i])];ct=.05*float(np.quantile(v,.9)-np.quantile(v,.1));dt=.05*float(np.quantile(raw,.9)-np.quantile(raw,.1));assert ct>0 and dt>0;threshold.append({'view':i+1,'C_estimated_scalar_contrast_cutoff':ct,'D_relative_scalar_contrast_cutoff':dt});
 for p,_,y,x in obs[obs[:,1]==i]:
  a0=CP[i,y,x]
  if np.isfinite(a0):
   for dy,dx in SAME:
    yy,xx=y+dy,x+dx
    if not (0<=yy<N and 0<=xx<N):continue
    q=match_grid[i,yy,xx]
    if q<0 or q==p or L[q]!=L[p]:continue
    a1=CP[i,yy,xx];dif=a0-a1
    if np.isfinite(dif)and abs(dif)>=ct:cp.append((p,q,i,int(np.sign(dif))))
  a0=DP[i,y,x];best=None
  if not np.isfinite(a0):continue
  for dy,dx in NEAR:
   yy,xx=y+dy,x+dx
   if not(0<=yy<N and 0<=xx<N and lab[i,yy,xx]==K+1 and np.isfinite(proxy[i,yy,xx])):continue
   dif=a0-DP[i,yy,xx]
   if not np.isfinite(dif)or abs(dif)<dt:continue
   if best is None or abs(dif)>best[0]:best=(abs(dif),int(np.sign(dif)),float(proxy[i,yy,xx]),yy,xx)
  if best is not None:dp.append((p,i,best[1],best[2],best[3],best[4]))
cp=np.array(cp,np.int32).reshape(-1,4);dp=np.array(dp,float).reshape(-1,6);ci=np.bincount(cp[:,:2].ravel(),minlength=len(P0));di=np.bincount(dp[:,0].astype(int),minlength=len(P0));cw=1/np.maximum(ci[cp[:,0]],ci[cp[:,1]])if len(cp)else np.empty(0);dw=1/di[dp[:,0].astype(int)]if len(dp)else np.empty(0);assert len(cw)==len(cp)and len(dw)==len(dp)
# Exact prior D A support independently reconstructed; only target support subset kept.
prev=np.load(D/'qualification/A-safe-support.npz',allow_pickle=False);old=prev['points'][np.isin(prev['labels'],np.arange(1,K+1))];oldL=prev['labels'][np.isin(prev['labels'],np.arange(1,K+1))];assert np.array_equal(P0,old)and np.array_equal(L,oldL)
O=H/'prepared';assert not O.exists();O.mkdir(mode=0o700);np.savez_compressed(O/'rank-observation-packet.npz',P0=P0,labels=L,observations=obs,C_pairs=cp,C_weights=cw,D_pairs=dp,D_weights=dw,axes=np.asarray([v['axes_right_up_back']for v in views]),target_m=target,span_m=span)
held=[(37.5,0),(-37.5,0),(82.5,0),(-82.5,0),(127.5,0),(-127.5,0),(167.5,0),(-167.5,0),(0,12.5),(90,-30),(180,-30)];r={'schema':'Q3-e17-actual-rank-observation-packet','source_safe_mask_sha256':ds['safe_mask_sha256'],'same_original_D_source_free_proxy_target_points_exact':True,'camera_sha256':sha(E/'train/camera.json'),'held_fresh_spec_only':held,'C_actual_input_sha256':sha(CR/'ai-depth-sheet.png'),'D_actual_inference_receipt_sha256':sha(D/'inference/inference-receipt.json'),'target_ids':cfg['selected_original_source_ids'],'point_counts':np.bincount(L,minlength=K+1)[1:].tolist(),'observations':len(obs),'C_estimated_same_lock_pairs':len(cp),'D_estimated_target_context_pairs':len(dp),'C_targets':np.unique(L[cp[:,0]]).tolist(),'D_targets':np.unique(L[dp[:,0].astype(int)]).tolist(),'C_pair_counts_by_target':[int(np.sum(L[cp[:,0]]==g))for g in range(1,K+1)],'D_pair_counts_by_target':[int(np.sum(L[dp[:,0].astype(int)]==g))for g in range(1,K+1)],'estimated_contrast_thresholds_only':threshold,'rank_packet_sha256':sha(O/'rank-observation-packet.npz'),'source_depth_fit_read':False};(O/'receipt.json').write_text(json.dumps(r,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(r,indent=2))
