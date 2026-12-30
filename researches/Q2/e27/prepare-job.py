"""Replay the exact observed Job from the retained Q2/e27 train-only raster files.
No target/native geometry or fitting. CLI: python prepare-job.py TRAIN_DIR OUTPUT_JSON
Output exclusive; verifies actual known corrected Job hash."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(sys.argv[1]);out=Path(sys.argv[2]);assert not out.exists()
rgb=np.asarray(Image.open(D/'0-rgb.png')).astype(int);m=np.asarray(Image.open(D/'0-owner.png')).astype(int)-1;side=np.asarray(Image.open(D/'90-owner.png')).astype(int)-1
yy,xx=np.indices(m.shape);roi=(xx>=271)&(xx<=352)&(yy>=279)&(yy<=320)
white=(m==0)&(rgb[:,:,0]>=230)&(rgb[:,:,1]>=215)&(abs(rgb[:,:,1]-rgb[:,:,2])<=2)&roi
mask=white|((m==12)|(m==26))&roi
Y,X=np.nonzero(mask);rr=np.array([[x+.5,np.min(np.flatnonzero(mask[:,x]))+.5,np.max(np.flatnonzero(mask[:,x]))+.5]for x in range(X.min(),X.max()+1)])
assert mask.sum()==1984 and white.sum()==768
left=[float(rr[0,0]-1),float(rr[0,1:].mean())];right=[float(rr[-1,0]+1),float(rr[-1,1:].mean())]
r=np.vstack([[left[0],left[1],left[1]],rr,[right[0],right[1],right[1]]]);N=len(r)-1;cuts=[0,N//3,2*N//3,N];arcs=[r[a:b+1,[0,k]].tolist()for k in [1,2]for a,b in zip(cuts,cuts[1:])]
iy,ix=np.nonzero(m==12);eye_y=int(round((iy.min()+iy.max())/2))
def extent(m,y,owner=0):
 x=np.flatnonzero(m[y]==owner);assert len(x);return x[0]+.5,x[-1]+.5
lft,rgt=extent(m,eye_y);cy,cx=np.where(m==0);chin_y=int(cy.max());chin_x=float(np.mean(cx[cy==chin_y])+.5)
jy=round(eye_y+.72*(chin_y-eye_y));jaw=extent(m,jy)[1]
mx=float((r[0,0]+r[-1,0])/2)
brow_coords=np.argwhere(m==33);bk=brow_coords[np.argmin(abs(brow_coords[:,1]+.5-mx))][1];brow_y=np.where(m[:,bk]==33)[0].max()+.5
ny,nx=np.where(m==64);my,mxx=np.where(np.asarray(Image.open(D/'0-mouth.png'))>0)
points={'left':[lft,eye_y+.5],'right':[rgt,eye_y+.5],'chin':[chin_x,chin_y+.5],'jaw':[jaw,jy+.5],
'inner':left,'outer':right,'upper':r[N//2,[0,1]].tolist(),'lower':r[N//2,[0,2]].tolist(),
'iris':[(float(ix.min())+ix.max()+1)/2,(float(iy.min())+iy.max()+1)/2],
'limbus':[float(ix.max()+.5),(float(iy.min())+iy.max()+1)/2],'brow':[float(bk+.5),float(brow_y)],
'nose':[float(nx.mean()+.5),float(ny.mean()+.5)],'lip':[float(mxx.mean()+.5),float(my.mean()+.5)],'mouth':[float(mxx.max()+.5),float(my[mxx==mxx.max()].mean()+.5)]}
py,px=np.where(side==12);ps=px[py==eye_y];assert len(ps)
bridge=extent(side,eye_y)[0];iris=float(ps.mean()+.5);sy,sx=np.where(side==0);sc=int(sy.max());scx=float(sx[sy==sc].min()+.5)
sil=[]
for y in range(int(brow_y),int(chin_y)-1,3):
 z=np.flatnonzero(side[y]==0)
 if len(z):sil.append([float(z.min()+.5),float(y+.5)])
j={'format':'face-pair/v1','points':points,'profile':[[bridge,eye_y+.5],[iris,eye_y+.5],[scx,sc+.5]],'profileMode':'features','eyelids':arcs,'jawline':[[float(extent(m,y)[1]),float(y+.5)]for y in range(eye_y,chin_y+1,3)],'silhouette':sil,'estimated':['iris','inner','outer'],'depthPrior':'auto'}
b=json.dumps(j,indent=2).encode();expected='d9a87656f59d13fef892e6b77886e366d676eeeae07d991d4a1333d68403ff71';h=hashlib.sha256(b).hexdigest()
assert h==expected,(h,expected)
with out.open('xb') as f:f.write(b)
print('Exact corrected Job',h,'source observation replay only; no fit')

