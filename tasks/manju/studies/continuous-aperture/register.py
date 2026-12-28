"""Frozen historical source camera approximation and source masks for one Manju R85 macro study.
No new camera model or source ground-truth claim. Shared fixed scale 264px/H and crown-only registration."""
from pathlib import Path
import json,hashlib,struct
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
D=Path(__file__).resolve().parent
R=Path('/home/ubuntu/animaker-migration62/consolidated-role-worktree')
V=R/'tasks/manju/inputs/turntables/gemini-bald-bust.mp4'
G=R/'dist/manju/current/semantic-rig.glb'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(G)=='bb2fb4fe3984f2419f7bbef62568c39b30a0d54bcc6c86a0d5d8a37462eb4de2'
# Actual source side reversal around 68–75; 76 is near +70; existing known clips
# from 0,42,86,138,176 and later near oblique210. Freeze regression frame IDs 76/210.
spec=[(0,0,'fit'),(42,-40,'fit'),(86,91,'fit'),(138,180,'fit'),(176,-90,'fit'),(76,72,'regression'),(210,-25,'regression')]
raw=G.read_bytes();n,_=struct.unpack_from('<II',raw,12);g=json.loads(raw[20:20+n]);buf=raw[28+n:]
head=next(x for x in g['nodes']if x.get('name')=='semantic_063_head');assert not any(k in head for k in ('matrix','translation','scale','rotation'))
p=g['meshes'][head['mesh']]['primitives'][0]
def ac(i,n):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]);o=v.get('byteOffset',0)+a.get('byteOffset',0);return np.ndarray((a['count'],n),dtype=dt,buffer=buf,offset=o,strides=(v.get('byteStride',n*dt.itemsize),dt.itemsize)).copy()
P=ac(p['attributes']['POSITION'],3).astype(float);F=ac(p['indices'],1).reshape(-1,3);E=np.unique(np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
def largest(m):
 l,n=ndi.label(m);c=np.bincount(l.ravel());c[0]=0;return l==np.argmax(c)
def contour2d(Q):
 # horizontal section of actual projected triangles
 spans={}
 for y in np.arange(0,360):
  edge=Q[E];lo=edge[:,:,1].min(1);hi=edge[:,:,1].max(1);sel=(lo<=y)&(hi>=y)&(hi-lo>1e-10);edge=edge[sel]
  if len(edge):
   d=edge[:,1]-edge[:,0];u=edge[:,0,0]+(y-edge[:,0,1])/d[:,1]*d[:,0];spans[y]=[u.min(),u.max()]
 return spans
result={'sourceVideoSha256':sha(V),'baselineGlbSha256':sha(G),'commonProjection':'orthographic 264px/H; front +Z; source crop x60..680 y40..760 downsample half; yaw prior from observed historical approximate settings; translation only from actual crown (top & midline) not lower face; no per-view scale/roll/tilt adjustment, actual source may drift.','pxPerH':264,'width':310,'height':360,'frames':{}}
board=Image.new('RGB',(310*len(spec),360*2),'white');draw=ImageDraw.Draw(board)
for i,(f,yaw,split) in enumerate(spec):
 src=D/'source'/f'f{f:03}.png';source=Image.open(src).convert('RGB').crop((60,40,680,760)).resize((310,360),Image.Resampling.LANCZOS)
 a=np.asarray(source).astype(int);bg=np.median(np.concatenate([a[:10].reshape(-1,3),a[:,:5].reshape(-1,3)]),0)
 whole=largest(np.abs(a-bg).max(2)>10);whole=largest(ndi.binary_fill_holes(ndi.binary_closing(whole,iterations=1)))
 # Anatomical skin support with no clothing; outside pigment/opening filled.
 skin=(a[:,:,0]-a[:,:,1]>11)&(a[:,:,0]-a[:,:,2]>18)&(a[:,:,0]>150)
 skin=largest(ndi.binary_fill_holes(ndi.binary_closing(skin,iterations=2)))
 # Whole outline valid above collars; mask off dark garment below.
 crownRows=np.flatnonzero(whole.sum(1)>4);top=int(crownRows[0])
 y=top+(1-P[:,1])*264;t=np.deg2rad(yaw);u=150+264*(P[:,0]*np.cos(t)-P[:,2]*np.sin(t))
 q=np.c_[u,y];c=contour2d(q);rows=np.arange(top+22,top+65);ds=[]
 for v in rows:
  if v in c and whole[v].any():
   x=np.flatnonzero(whole[v]);ds.append(float((x[0]+x[-1]+1)/2-np.mean(c[v])))
 dx=float(np.median(ds));u+=dx
 centerX=150+dx;centerY=1-(180-top)/264
 # Only skin silhouette in visible neck portion; preserve actual mask not invented hidden.
 # union crown/body until face intersects collar; inspect skin vs whole below
 pix=np.asarray(source).copy();pix[~skin]=(215,215,215)
 whole_out=D/'source'/f'whole-f{f:03}.png';skin_out=D/'source'/f'skin-f{f:03}.png';rgb_out=D/'source'/f'crop-f{f:03}.png';Image.fromarray(whole.astype('uint8')*255).save(whole_out);Image.fromarray(skin.astype('uint8')*255).save(skin_out);source.save(rgb_out)
 board.paste(source,(310*i,0));board.paste(Image.fromarray(pix),(310*i,360));draw.text((310*i+5,4),f'f{f} | {yaw}deg | {split}',fill='black')
 result['frames'][str(f)]={'yaw':yaw,'split':split,'sourceFrameSha256':sha(src),'rgbCropSha256':sha(rgb_out),'wholeMaskSha256':sha(whole_out),'skinMaskSha256':sha(skin_out),'crownTopRow':top,'crownOnlyShiftPx':dx,'centerX':centerX,'centerY':centerY,'skinYBounds':[int(np.where(skin)[0].min()),int(np.where(skin)[0].max())]}
(D/'registered-cameras.json').write_text(json.dumps(result,indent=2)+'\n')
board.save(D/'source-registration.jpg',quality=94);print(json.dumps(result['frames']))
