"""Training-only 2D image backprojection diagnostic: no source mesh input."""
import numpy as np,json,sys
from scipy.ndimage import label,distance_transform_edt,binary_dilation
from scipy.optimize import linear_sum_assignment
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from collections import defaultdict
D=Path(__file__).parent;M=json.loads((D/'train/cameras.json').read_text());S=M['size'];SC=M['scale'];A=np.asarray(M['cameras'])[:,0][:,[0,2]]
ms=np.array([np.asarray(Image.open(D/f'train/mask-{i:02}.png'))==255 for i in range(len(A))])
top=max(int(np.where(m)[0].min())for m in ms);bottom=min(int(np.where(m)[0].max())for m in ms)
step=.0018;ax=np.arange(-.14,.14+step/2,step);xx,zz=np.meshgrid(ax,ax,indexing='ij');pts=np.stack([xx,zz],-1).reshape(-1,2);proj=pts@A.T*SC+S/2-.5
rows=np.arange(bottom-1,340,-2);sections=[];fields=[]
for row in rows:
 field=np.full(len(pts),1e5)
 for i,m in enumerate(ms):
  r=m[row];q=distance_transform_edt(r)-distance_transform_edt(~r);v=np.interp(proj[:,i],np.arange(S),q,left=-1000,right=-1000)+.5;field=np.minimum(field,v)
 g=(field.reshape(xx.shape)>0);lab,n=label(g,structure=np.ones((3,3)));comps=[]
 for j in range(1,n+1):
  ids=np.flatnonzero(lab.ravel()==j)
  if len(ids)<4:continue
  P=pts[ids];c=P.mean(0);Q=P-c;C=Q.T@Q/max(1,len(Q));e,u=np.linalg.eigh(C)
  comps.append(dict(ids=ids,c=c,area=len(ids),cov=C,axis=u[:,-1]))
 sections.append(comps);fields.append(g)
# primary track association upward from terminal tips with distance+area continuity; ambiguous merges recorded, not silently trusted.
tracks=[];active={}
for k,cs in enumerate(sections):
 prev=sections[k-1] if k else []
 if not k:
  for i,c in enumerate(cs):tracks.append([dict(k=k,comp=i,conf=True)]);active[i]=len(tracks)-1
  continue
 cost=np.zeros((len(prev),len(cs)))+1e5;adj=np.zeros_like(cost,bool)
 for i,p in enumerate(prev):
  for j,q in enumerate(cs):
   d=np.linalg.norm(p['c']-q['c']);inter=np.intersect1d(p['ids'],q['ids']).size
   # gate plausible step based on real mask horizontal changes, not source geometry
   if d<.009 or inter>0:
    adj[i,j]=True;cost[i,j]=d/.006+.25*abs(np.log(q['area']/p['area']))-.55*inter/max(1,min(p['area'],q['area']))
 assigned={};newactive={}
 if len(prev)and len(cs):
  rr,cc=linear_sum_assignment(cost)
  for i,j in zip(rr,cc):
   if cost[i,j]>3.0 or i not in active:continue
   tr=active[i];conf=(adj[i].sum()==1 and adj[:,j].sum()==1);tracks[tr].append(dict(k=k,comp=j,conf=bool(conf)));newactive[j]=tr;assigned[j]=i
 for j,q in enumerate(cs):
  if j not in newactive:
   tracks.append([dict(k=k,comp=j,conf=bool(adj[:,j].sum()==0))]);newactive[j]=len(tracks)-1
 active=newactive
# Store observation-only compact tracks; all source geometric truth excluded.
records=[]
for i,tt in enumerate(tracks):
 r=[]
 for t in tt:
  c=sections[t['k']][t['comp']];r.append(dict(k=t['k'],row=int(rows[t['k']]),y=float((S/2-(rows[t['k']]+.5))/SC),center=c['c'].tolist(),area=int(c['area']),cov=c['cov'].tolist(),conf=t['conf']))
 records.append(dict(id=i,n=len(r),conf=sum(q['conf']for q in r),firstRow=r[0]['row'],lastRow=r[-1]['row'],maxArea=max(q['area']for q in r),obs=r))
print('rows',top,bottom,len(rows),'observed components per row',[(a,int(sum(len(q)==a for q in sections)))for a in sorted(set(map(len,sections)))])
print('tracks >= 4 levels')
for t in sorted(records,key=lambda a:-a['n']):
 if t['n']>=4:print(t['id'],t['n'],t['conf'],t['firstRow'],t['lastRow'],t['maxArea'])
(D/'preflight/observed-lower-dense-tracks.json').write_text(json.dumps(dict(scope='derived from new true training masks only, no source mesh',rows=rows.tolist(),grid=step,tracks=records),indent=1))
# Derived observation visualization, top/down y. Color stable track >=4, tiny ghosts gray.
W=160;H=len(rows)*5+42;board=Image.new('RGB',(2*W,H),'white');dr=ImageDraw.Draw(board);font=ImageFont.truetype('DejaVuSans.ttf',11)
cols=[(37,88,137),(163,63,59),(52,142,81),(162,131,41),(131,78,180),(58,157,166),(195,96,151),(69,69,69)]
for k,row in enumerate(rows):
 for i,t in enumerate(records):
  for a in t['obs']:
   if a['k']!=k:continue
   col=cols[i%len(cols)]if t['n']>=4 else (170,170,170);v=np.array(a['center']);rr=np.sqrt(np.diag(a['cov']))*1.8
   for ax0 in range(2):
    x0=ax0*W+W/2+v[ax0]*500;y=16+k*5;dr.line((x0-rr[ax0]*500,y,x0+rr[ax0]*500,y),fill=col,width=4);dr.ellipse((x0-2,y-2,x0+2,y+2),fill=col)
dr.text((3,2),'x by descending y',font=font,fill='black');dr.text((W+3,2),'z by descending y',font=font,fill='black')
board.save(D/'preflight/observed-lower-dense-tracks-private.png')
# Save observation grid sections for further actual training-only topology preflight, not raw source.
np.savez_compressed(D/'preflight/observed-lower-dense-sections.npz',rows=rows,axis=ax,occupancy=np.array(fields))
