from pathlib import Path
import json,hashlib,time
import numpy as np
from scipy.ndimage import label,gaussian_filter1d,distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;Q=json.load(open(D/'qualification.json'));m=np.load(D/'private-observation.npz');S=Q['source_cam']['S'];N=128;FONT=lambda n:ImageFont.load_default(size=n)
def thin(im):
 x=np.pad(im.astype(bool),1)
 while True:
  change=0
  for k in [0,1]:
   c=x[1:-1,1:-1];p2=x[:-2,1:-1];p3=x[:-2,2:];p4=x[1:-1,2:];p5=x[2:,2:];p6=x[2:,1:-1];p7=x[2:,:-2];p8=x[1:-1,:-2];p9=x[:-2,:-2];p=[p2,p3,p4,p5,p6,p7,p8,p9];n=sum(v.astype('u1')for v in p);t=sum((~a&b).astype('u1')for a,b in zip(p,p[1:]+p[:1]));rule=(~(p2&p4&p6)&~(p4&p6&p8))if k==0 else (~(p2&p4&p8)&~(p2&p6&p8));drop=c&(n>=2)&(n<=6)&(t==1)&rule;change+=drop.sum();c[drop]=False
  if not change:return x[1:-1,1:-1]
def skeleton(mask):
 lab,n=label(mask,structure=np.ones((3,3)));sz=np.bincount(lab.ravel());k=np.argmax(sz[1:])+1;sub=lab==k;s=thin(sub);pts=np.argwhere(s);ind={tuple(v):i for i,v in enumerate(pts)};e=[];w=[]
 for i,(y,x)in enumerate(pts):
  for a,b in [(0,1),(1,0),(1,1),(1,-1)]:
   j=ind.get((y+a,x+b))
   if j is not None:e.extend([(i,j),(j,i)]);w.extend([np.hypot(a,b),np.hypot(a,b)])
 e=np.array(e);G=coo_matrix((w,(e[:,0],e[:,1])),shape=(len(pts),len(pts))).tocsr();deg=np.diff(G.indptr);end=np.flatnonzero(deg==1)
 assert len(end)>=2,'no source skeleton endpoints';dis,prev=dijkstra(G,indices=end,return_predecessors=True);ii,jj=np.unravel_index(np.argmax(dis[:,end]),(len(end),len(end)));a=end[ii];b=end[jj];assert np.isfinite(dis[ii,b]);route=[int(b)]
 while route[-1]!=a:route.append(int(prev[ii,route[-1]]));assert route[-1]>=0
 raw=pts[route][:,[1,0]].astype(float)+.5
 if raw[0,1]<raw[-1,1]:raw=raw[::-1]
 smooth=gaussian_filter1d(raw,2.,axis=0,mode='nearest');smooth[[0,-1]]=raw[[0,-1]];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(smooth,axis=0),axis=1))];keep=np.r_[True,np.diff(arc)>1e-6];smooth=smooth[keep];arc=arc[keep];arc/=arc[-1];t=np.linspace(0,1,N);p=np.stack([np.interp(t,arc,smooth[:,j])for j in range(2)],1);r=distance_transform_edt(sub)
 return p,s,sub,{'largest_8connected_fraction':float(sub.sum()/mask.sum()),'skeleton_pixels':len(pts),'skeleton_endpoints':len(end),'principal_path_pixels':len(route),'principal_path_fraction':len(route)/len(pts),'root_y_minus_tip_y_px':float(p[0,1]-p[-1,1]),'minimum_Y_turn_index':int(np.argmin(p[:,1])),'curve_arc_px':float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())}
data={};p=[];a=[];board=Image.new('RGB',(2*S, S+90),(246,243,238));g=ImageDraw.Draw(board);g.text((8,6),'PRIVATE actual source observed root-to-tip medial paths',font=FONT(23),fill='#23384a');g.text((8,39),'Source isolated masks. Cyan physical image skeleton, orange longest path. Not true native 3D centerline.',font=FONT(14),fill='#23384a')
for k,yaw in enumerate([180,90]):
 pts,s,mask,r=skeleton(m[f'iso_{yaw}']);p.append(pts);a.append(r);im=np.full((S,S,3),248,'u1');im[mask]=[70,77,82];im[s]=[56,201,217];I=Image.fromarray(im);d=ImageDraw.Draw(I);d.line([tuple(t)for t in pts],fill='#f9a65d',width=3);d.ellipse((pts[0,0]-4,pts[0,1]-4,pts[0,0]+4,pts[0,1]+4),fill='#65cb9a');d.ellipse((pts[-1,0]-4,pts[-1,1]-4,pts[-1,0]+4,pts[-1,1]+4),fill='#ea889e');board.paste(I,(k*S,80));g.text((k*S+8,66),f'Yaw {yaw}° (green root lower; coral free tip)',font=FONT(14),fill='#23384a')
board.save(D/'private-source-skeleton.jpg',quality=92);p=np.stack(p)
# actual source 2D paths only, branch-aware monotone DTW; no target 3D truth.
dy=np.gradient(p[:,:,1],axis=1);pyd=gaussian_filter1d(dy,1.5,axis=1);sg=np.where(abs(pyd)>.25,np.sign(pyd),0)
cost=((p[0,:,None,1]-p[1,None,:,1])/4.)**2+.25*((sg[0,:,None]*sg[1,None,:])<0)
band=int(.20*(N-1));dp=np.full((N,N),np.inf);back=np.full((N,N,2),-1,int);dp[0,0]=cost[0,0];moves=[(1,1),(1,2),(2,1)]
for i in range(N):
 for j in range(max(0,i-band),min(N,i+band+1)):
  if i==0 and j==0:continue
  for a0,b0 in moves:
   if i<a0 or j<b0:continue
   # cost endpoints and midpoint of skipped samples; equal monotone total arc constraint.
   c=dp[i-a0,j-b0]+cost[i,j]
   if (a0,b0)!=(1,1):c+=.5*(cost[i-1,j-1]+cost[i-a0//2,j-b0//2])
   if c<dp[i,j]:dp[i,j]=c;back[i,j]=[i-a0,j-b0]
assert np.isfinite(dp[-1,-1]);path=[[N-1,N-1]]
while path[-1]!=[0,0]:x,y=path[-1];path.append(back[x,y].tolist());assert path[-1][0]>=0
path=np.array(path[::-1]);jmap=np.interp(np.arange(N),path[:,0],path[:,1]);g1=np.stack([np.interp(jmap,np.arange(N),p[1,:,i])for i in range(2)],1);A=p[0,:,1]-p[1,:,1];B=p[0,:,1]-g1[:,1]
# Compare branch turn alignment; source visible path Y is approximate center only.
res={'source_path_qualification':a,'equal_arc_epipolar_RMS_px':float(np.sqrt(np.mean(A*A))),'DTW_epipolar_RMS_px':float(np.sqrt(np.mean(B*B))),'A_max_error_px':float(abs(A).max()),'B_max_error_px':float(abs(B).max()),'DTW_max_normalized_arc_shift':float(abs(jmap-np.arange(N)).max()/(N-1)),'DTW_paired_steps':len(path),'true_source_material_correspondence_known':False,'source_observation_only':'Two actual source image masks and actual skeleton path; y monotone branch direction considered; matching is a conditional image-centerline parameterization, not recovered true native material identity.'}
np.savez_compressed(D/'private-observed-paths.npz',paths=p,dtw_index=jmap,dtw_path=path);(D/'centerline-qualification.json').write_text(json.dumps(res,indent=2));print(res)
