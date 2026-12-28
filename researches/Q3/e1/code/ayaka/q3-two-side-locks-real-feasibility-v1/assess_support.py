"""Observation-only spatial support, not a surface reconstruction. Actual visible ID + background; unknown occluders are not negative."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,label
D=Path(__file__).resolve().parent;B=D.parent/'q3-visible-marker-selection-real-v1';T=D.parent/'q3-targeted-side-views-real-v1'
obs=json.loads((B/'train/B-observations.json').read_text());add=[json.loads((T/f'train/T-obs-{j:02}.json').read_text())for j in range(2)]
views=obs['views']+add;cams=np.array([v['camera']for v in views])
pal=np.array([[225,63,64],[65,195,83],[65,122,229],[229,180,55],[163,158,156],[242,240,238]],int)
imgs=[np.array(Image.open(B/f'train/id-{j:02}.png'))for j in range(8)]+[np.array(Image.open(D/f'id-extra-{j:02}.png'))for j in range(2)]
ids=np.array([np.argmax(np.all(x[:,:,None,:]==pal[None,None,:,:],axis=3),axis=2)for x in imgs])
# True observations only, no context depth or position. The total silhouette excludes
# points projecting in clear background, but a non-target foreground ID is unknown.
bg=[distance_transform_edt(i==5) for i in ids]
# Bounds derive from visible source pixel supports, broad 0.4m region about registered head origin.
axis=np.arange(-.20,.2001,.0015);x,z=np.meshgrid(axis,axis,indexing='ij');M=len(axis);Y=np.arange(.09,.326,.01)
grid=np.c_[x.ravel(),np.zeros(x.size),z.ravel()];pairs=[(i,j)for i in range(10)for j in range(i+1,10)if np.linalg.norm(np.cross(cams[i,2],cams[j,2]))>=.35]
out={}
for k in [2,3]:
 dist=[distance_transform_edt(i!=k) if np.any(i==k)else np.full(i.shape,np.inf)for i in ids];rows=[]
 for y in Y:
  P=grid.copy();P[:,1]=y;xy=np.array([np.floor((P@c.T)[:,:2]*[720,-720]+360).astype(int)for c in cams])
  positive=[];negative=[]
  for i,uv in enumerate(xy):
   valid=(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<720)&(uv[:,1]<720);u=np.clip(uv,0,719);positive.append(valid&(dist[i][u[:,1],u[:,0]]<=1.0));negative.append(valid&(bg[i][u[:,1],u[:,0]]>1.0))
  positive=np.array(positive);negative=np.array(negative);rank=np.zeros(len(P),bool)
  for i,j in pairs:rank|=positive[i]&positive[j]
  support=positive.sum(0);ok=rank&~negative.any(0)
  if not ok.any():
   rows.append({'ym':float(y),'status':'none'});continue
  maxn=int(support[ok].max());high=ok&(support==maxn);lab,n=label(high.reshape(M,M),structure=np.ones((3,3),int))
  xy2=P[high][:,[0,2]];low=xy2.min(0);hi=xy2.max(0);comps=[]
  for c in range(1,n+1):
   cc=P[lab.ravel()==c][:,[0,2]];comps.append({'count':len(cc),'meanXZmm':(cc.mean(0)*1000).tolist(),'spanXZmm':((cc.max(0)-cc.min(0))*1000).tolist()})
  rows.append({'ym':float(y),'status':'ambiguous'if n>1 or np.max(hi-low)>.020 else 'localized','maxPositiveViews':maxn,'positiveCells':int(ok.sum()),'maxSupportCells':int(high.sum()),'components':n,'spanXZmm':((hi-low)*1000).tolist(),'centerXZmm':(xy2.mean(0)*1000).tolist(),'clusters':comps})
 out[f'C{k}']=rows
(D/'observation-only-section-support.json').write_text(json.dumps({'scope':'actual observed visible IDs + clear background; all other foreground unknown; 1 pixel tolerance, grid 1.5mm, positive nonparallel rank sin>.35, max visible-view count; no source geometry priors or fitted mesh','pairCount':len(pairs),'rows':out},indent=2))
for k,rows in out.items():
 print(k)
 for q in rows:print(f'{q["ym"]*1000:5.0f}',q["status"],q.get('maxPositiveViews'),q.get('components'),[round(x,1)for x in q.get('spanXZmm',[])], [round(x,1)for x in q.get('centerXZmm',[])])
