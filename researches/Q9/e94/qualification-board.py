"""Actual source-only first-hit board from frozen original private native geometry, same cameras."""
from source import *
import ctypes
from PIL import Image,ImageDraw,ImageFont
lib=Path('ANIMAKE_LOCAL_PATHS/e94/p005');L=ctypes.CDLL(str(lib));raster=L.raster;raster.restype=None
ptr=lambda a:ctypes.c_void_p(np.ascontiguousarray(a).ctypes.data)
S0=440;Q=J(D/'qualification.json');assert not Q['qualified'] and S(D/'private-source/source-lineage-and-observation.npz')==Q['actualPrivateQualificationSourceEvidenceSHA256']
a=np.load(D/'private-source/source-lineage-and-observation.npz');P=a['allSourcePhysicalWorldP'];F0=a['allSourcePhysicalF'];ids=a['localToPhysical'];T0=P[F0];cross=np.cross(T0[:,1]-T0[:,0],T0[:,2]-T0[:,0]);cl=np.linalg.norm(cross,axis=1);FN=np.divide(cross,cl[:,None],out=np.zeros_like(cross),where=cl[:,None]>0);N=np.zeros_like(P)
for i in range(3):np.add.at(N,F0[:,i],cross)
n=np.linalg.norm(N,axis=1);N=np.divide(N,n[:,None],out=np.zeros_like(N),where=n[:,None]>0);owner=np.full(len(F0),2,dtype='<i4');owner[a['originalFaceIDs']]=1;F=np.ascontiguousarray(F0,'<i4');vis=a['visiblePerCamera'];inter=a['interiorLocal'];anchors=a['anchorLocal'];lookup={int(j):i for i,j in enumerate(inter)};target=np.asarray(Q['actualSourceTargetM']);span=cfg()['cameraSpanM']
C=Image.new('RGB',(1900,660),(249,249,247));d=ImageDraw.Draw(C);ff='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';fb='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf';font=lambda n,b=False:ImageFont.truetype(fb if b else ff,n)
def text(xy,s,n=17,b=False):d.text(xy,s,font=font(n,b),fill='#22363e')
text((20,12),'Q9/e94 original qualification | Actual native three-boundary pelvis branch',33,True)
text((20,56),'Four fixed continuous first-hit native cameras observe all 742 interior vertices; 96 graph-spaced actual anchors marked only where visible.',20)
for k,c in enumerate(cfg()['cameras']):
 ax=camera_axes(c['yaw'],c['pitch']);u=(P-target)@ax.T;screen=np.ascontiguousarray(np.stack([S0/2+u[:,0]*S0/span,S0/2-u[:,1]*S0/span,u[:,2]],axis=1),'<f8');ncam=np.ascontiguousarray(N@ax.T,'<f8');fncam=np.ascontiguousarray(FN@ax.T,'<f8');light=np.ascontiguousarray([-.4,.65,.65],'<f8');depth=np.full((S0,S0),-np.inf,'<f8');own=np.zeros((S0,S0),'<i4');face=np.full((S0,S0),-1,'<i4');sm=np.full((S0,S0),246,'u1');fl=sm.copy();wi=sm.copy()
 raster(ctypes.c_int(S0),ptr(screen),ptr(ncam),ptr(fncam),ptr(F),ctypes.c_int(len(F)),ptr(owner),ptr(light),ctypes.c_double(.53),ctypes.c_double(.47),ctypes.c_double(.72),ctypes.c_double(.65),ptr(depth),ptr(own),ptr(face),ptr(sm),ptr(fl),ptr(wi))
 rgb=np.repeat(sm[...,None],3,axis=2);roi=own==1;rgb[roi]=(rgb[roi].astype(float)*.7+np.asarray([80,190,190])*.3).astype('u1')
 im=Image.fromarray(rgb);dr=ImageDraw.Draw(im);actual=[int(j)for j in anchors if vis[k,lookup[int(j)]]]
 for j in actual:
  x,y=screen[ids[j],:2];dr.ellipse((x-3,y-3,x+3,y+3),fill='#fc6a32',outline='#513018')
 x0=15+470*k;text((x0,97),f'{c["id"]}: {int(vis[k].sum())} true hits',21,True);C.paste(im,(x0,133));text((x0,580),f'{len(actual)} of fixed96 anchors visible',17)
text((20,619),'Teal = native branch surface frontmost pixels; orange = actual selected visible anchor. Original STOP: zero never-visible points; not a geometric fit failure.',18)
out=D/'actual-original-qualification.jpg';assert not out.exists();C.save(out,quality=95,subsampling=0);print(S(out))
