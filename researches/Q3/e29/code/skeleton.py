import numpy as np
from scipy.ndimage import label,gaussian_filter1d,distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
N=128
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
