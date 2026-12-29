import sys,json,hashlib
from pathlib import Path
import os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,str(Path(os.environ['ANIMAKE_HEAD_OPT_HELPERS']).resolve(strict=True)));sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO']).resolve(strict=True)/'base/qa'))
from opt_head import load,components
from render_views import Camera,raster,clay,visible_edges
from strict_crossing_gate import exact
g=load('Sick')['g'];P,T=g['P'],g['T'];cs=components(P,g['F']);f=np.repeat(np.arange(len(g['F'])),[len(x)-2 for x in g['F']]);e=np.isin(f,cs[7]['rawFaceIndices']);ei=np.unique(T[e]);E,ET=P[ei],np.searchsorted(ei,T[e]);assert len(E)==503 and len(ET)==974
ctr=np.array([.0684,1.149,.026]);span=.048;S=360
def draw(y,p):
 c=Camera(ctr,span,y,p,(S,S));Q=c(E);hit,b,dep=raster(Q,ET,c.size,one_sided=False);cl=clay(E,ET,hit,c);w=cl.copy();w[visible_edges(Q,ET,dep,c.span*.0012)]=[67,85,102]
 n=np.cross(E[ET[:,1]]-E[ET[:,0]],E[ET[:,2]]-E[ET[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12);nc=n@c.axes.T
 m=hit>=0;norm=np.full(cl.shape,248,np.uint8);norm[m]=np.round((nc[hit[m]]+1)*127.5).astype('u1')
 return cl,w,norm,{'camera':c.describe(),'foregroundPx':int(m.sum()),'visibleActualTriangleCount':int(len(np.unique(hit[m]))),'frontFacingPixels':int((nc[hit[m],2]>.2).sum())}
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,13);angles=[(45,0),(90,0),(135,0),(90,25)];s=300;board=Image.new('RGB',(s*4,(s+24)*3+64),'#eeeae2');d=ImageDraw.Draw(board);d.text((10,5),'Actual Sick CC0 native right pinna | organic relief qualification',font=F,fill='#25435a');d.text((10,32),'Real native 503V/974T open source shell. Actual geometric clay, visible wire, camera-space facet normals.',font=sm,fill='#25435a')
rows=[]
for i,(y,p)in enumerate(angles):
 a,b,c,r=draw(y,p);rows.append(r)
 for j,img in enumerate([a,b,c]):
  yy=64+j*(s+24);board.paste(Image.fromarray(img).resize((s,s)),(i*s,yy));d.text((i*s+5,yy+s+4),['actual clay','true visible wire','camera geometric normal'][j],font=sm,fill='#25435a')
 d.text((i*s+5,48),f'{y}° / elev{p}',font=sm,fill='#25435a')
board.save('actual-sick-ear-qualification.jpg',quality=93)
out={'sourceNativeFbxSHA':hashlib.sha256(load('Sick')['raw']).hexdigest(),'sourceEar':{'V':len(E),'T':len(ET),'boundary':cs[7]['boundaryEdges'],'strictSelf':len(exact(E.astype(float),ET,np.ones(len(ET),bool)))},'views':rows,'boardSHA':hashlib.sha256(Path('actual-sick-ear-qualification.jpg').read_bytes()).hexdigest()}
Path('qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
