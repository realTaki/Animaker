"""Freeze only actually visible source component pixels and calibrated camera data, no source 3D."""
from pathlib import Path
import json,hashlib,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,map_coordinates
D=Path(__file__).resolve().parent;B=D.parent/'q3-visible-marker-selection-real-v1';T=D.parent/'q3-targeted-side-views-real-v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
 b=json.loads((B/'train/B-observations.json').read_text());v=b['views']+[json.loads((T/f'train/T-obs-{j:02}.json').read_text())for j in range(2)]
 cams=np.array([q['camera']for q in v]);assert len(v)==10
 pal=np.array([[225,63,64],[65,195,83],[65,122,229],[229,180,55],[163,158,156],[242,240,238]])
 paths=[B/f'train/id-{j:02}.png'for j in range(8)]+[D/f'id-extra-{j:02}.png'for j in range(2)]
 imgs=[np.asarray(Image.open(p))for p in paths];m=[np.all(x[:,:,None,:]==pal[None,None,:,:],axis=3)for x in imgs];assert all(a.sum(2).min()==1 and a.sum(2).max()==1 for a in m)
 ids=np.array([np.argmax(a,axis=2)for a in m],np.uint8)
 support=json.loads((D/'observation-only-section-support.json').read_text())['rows']
 arr={'cameras':cams,'ids':ids};meta={'angles':[q['angle']for q in v],'sourceAssistedVisibleIDs':True,'inputIDsSHA256':[sha(p)for p in paths],'supportSHA256':sha(D/'observation-only-section-support.json'),'counts':{}}
 for k in [2,3]:
  rows=[q for q in support[f'C{k}']if .13999<=q['ym']<=.25001];assert len(rows)==12 and all(q['maxPositiveViews']>=4 for q in rows)
  C=np.array([[q['centerXZmm'][0],q['ym']*1000,q['centerXZmm'][1]]for q in rows])/1000
  arr[f'center{k}']=C;visible=[];counts=[]
  for j,c in enumerate(cams):
   xy=(C@c.T)[:,:2]*[720,-720]+360
   mask=ids[j]==k;z=np.argwhere(mask)[:,::-1]+.5
   if len(z)==0:near=np.full(len(C),False);sample=np.empty((0,2))
   else:
    dist=np.linalg.norm(z[:,None,:]-xy[None,:,:],axis=2);near=dist.min(0)<=1.5;near[[0,-1]]=False;idx=dist.argmin(1);dd=dist.min(1);S=[]
    for i in range(1,11):
     zi=z[(idx==i)&(dd<=7)&near[i]]
     if len(zi)>12:zi=zi[np.linspace(0,len(zi)-1,12,dtype=int)]
     S.extend(zi.tolist())
    sample=np.asarray(S,float).reshape(-1,2)
   arr[f'sample{k}-{j}']=sample;visible.append(near);counts.append(len(sample))
  arr[f'visible{k}']=np.array(visible,bool)
  meta['counts'][f'C{k}']={'visibleSampleStationsPerView':np.sum(visible,axis=1).tolist(),'samplePixelsPerView':counts,'sampleTotal':sum(counts)}
 np.savez_compressed(D/'train/observations.npz',**arr)
 meta['observationArraysSHA256']=sha(D/'train/observations.npz')
 (D/'train/observation-receipt.json').write_text(json.dumps(meta,indent=2));print(meta['counts'])
