"""Render actual original retained triangle surfaces and native/inferred quad edge metadata. Reporting only."""
from pathlib import Path
from collections import Counter
import sys,hashlib,json,numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
from scipy.ndimage import minimum_filter
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();J=lambda f:json.load(open(D/f))
r=J('result.json');assert r['actualCandidateFreezeSHA256']==S(D/'candidate-freeze.sha256')
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';bold='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
def F(n,b=False):return ImageFont.truetype(bold if b else font,n)
def text(d,xy,s,n=18,b=False,c='#152b3c'):d.text(xy,s,font=F(n,b),fill=c)
def mask_edges(xyz,es,near,span):
 h,w=near.shape
 if not len(es):return np.zeros((h,w),bool)
 es=np.asarray(es,int);a,b=xyz[es[:,0]],xyz[es[:,1]];steps=np.maximum(np.ceil(np.abs(b-a)[:,:2].max(1)),1).astype(int)+1
 run=np.repeat(np.arange(len(es)),steps);step=np.arange(steps.sum())-np.repeat(np.cumsum(steps)-steps,steps);v=a[run]+(step/(steps[run]-1))[:,None]*(b-a)[run]
 x=np.floor(v[:,0]).astype(int);y=np.floor(v[:,1]).astype(int);ok=(x>=0)&(x<w)&(y>=0)&(y<h);x,y,z=x[ok],y[ok],v[ok,2]
 depth=minimum_filter(np.where(np.isfinite(near),near,np.inf),size=3,mode='constant',cval=np.inf);seen=(z>=depth[y,x]-span*.003)|np.isinf(depth[y,x])
 out=np.zeros((h,w),bool);out[y[seen],x[seen]]=True;return out
def panels(k):
 mesh=np.load(D/'observed'/f'{k}.npz');P,T=mesh['P'],mesh['T'];truth=np.load(D/'evaluator-private'/f'{k}.npz');t=truth['actualOriginalNativeTrueQuadPairShuffledTriangleIDs'];truthps=set(map(tuple,t.tolist()))
 es=set(tuple(e)for e in np.unique(np.sort(np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]),axis=1),axis=0));true=set()
 for a,b in truthps:
    e=tuple(sorted(set(T[a])&set(T[b])))
    if len(e)==2:true.add(e)
 size=490;lo=P.min(0);hi=P.max(0);mid=(lo+hi)/2;span=float(np.linalg.norm(hi-lo)*.94);yaw=25 if k=='Body'else 165;cam=Camera(mid,span,yaw,0,(size,size));xyz=cam(P);hit,_,near=raster(xyz,T,cam.size,one_sided=False);base=clay(P,T,hit,cam);result=[]
 for a in ('Truth','A','B'):
    if a=='Truth':di=true;wrong=set()
    else:
       z=np.load(D/'candidate-metadata'/f'{k}-{a}.npz');p=z['pairs'];di=set(tuple(sorted(x))for x in z['originalSharedEdge'].tolist());wrong=set(tuple(sorted(e))for pp,e in zip(p.tolist(),z['originalSharedEdge'].tolist())if tuple(pp)not in truthps)
    arr=base.copy();wire=mask_edges(xyz,sorted(es-di),near,span);arr[wire]=[64,87,103]
    wrongm=mask_edges(xyz,sorted(wrong),near,span);arr[wrongm]=[224,50,58]
    result.append(Image.fromarray(arr))
 return result,cam.describe()
P=22;n=310;W=3*(n+8)+2*P;H=2*(n+94)+181
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a)
text(d,(P,12),'Recover native quad pairing: original actual source',29,True)
text(d,(P,49),'Same real underlying triangular facets. Dark = retained edge metadata; red = incorrectly inferred pair diagonal.',16)
views={}
for i,k in enumerate(('Body','Hair_back')):
 xs,c=panels(k);views[k]=c;y=116+i*(n+94);rr=r['roles'][k];title='Body (native name, head-sized)'if k=='Body'else 'Hair_back (actual native hair)'
 text(d,(P,y-40),title+'  •  '+f"{rr['actualSourceT']:,}T / {rr['actualActualNativeAuthoredQuadPairs']:,} true quads",19,True)
 for j,l in enumerate(['True author polygons','A: geometric pairing','B: geometry + UV']):
  x=P+j*(n+8);text(d,(x,y-14),l,18,True);a.paste(xs[j].resize((n,n),Image.Resampling.LANCZOS),(x,y+12))
 for j,a0 in [(1,'A'),(2,'B')]:
  x=P+j*(n+8);v=rr['arms'][a0];text(d,(x,y+n+14),f"{100*v['actualNativeExactPairPrecision']:.2f}% exact pairs  |  {v['actualIncorrectPairCount']} incorrect",17,True)
  text(d,(x,y+n+37),f"Original triangle incidences merged: {v['actualAuthoredStandaloneTriangleIncidencesWronglyGrouped']}",15)
text(d,(P,H-61),f"Macro 86.75% -> 88.85% exact pairs (+2.10pp). Strict 4/5: hair remains below absolute gates.",21,True)
text(d,(P,H-30),'Actual source triangles remain unchanged; visible overlay shows grouping labels only, not quad remeshing.',17)
a.save(D/'actual-native-quad-pairing.jpg',quality=95,subsampling=0)
# Actual full-res source-derived panels, wire details inspectable separately.
n=490;W=3*(n+8)+2*P;H=2*(n+70)+116
a=Image.new('RGB',(W,H),'#f5f7fa');d=ImageDraw.Draw(a);text(d,(P,15),'Actual source topology: original authored pair identities vs inferred grouping',32,True)
text(d,(P,56),'True native wire, geometric metadata, UV-assisted metadata; incorrect inferred diagonal marks are red.',19)
for i,k in enumerate(('Body','Hair_back')):
 xs,c=panels(k);y=110+i*(n+70)
 for j,l in enumerate(('True authored quad wire','Geometry-only candidate A','Geometry + UV candidate B')):
  x=P+j*(n+8);text(d,(x,y-21),k+' / '+l,20,True);a.paste(xs[j],(x,y+5))
text(d,(P,H-35),'Actual source wire and original retained native triangles. Isolated source components, visible edges only. No stock model reconstruction.',20)
a.save(D/'actual-native-quad-detail.jpg',quality=95,subsampling=0)
(D/'visual-camera-receipt.json').write_text(json.dumps({'scope':'Actual original native physical facet geometry, same camera across exact authored quad labels and both inferred grouping metadata. CPU source clay/wire visible edge overlay; red indicates actual incorrect inferred shared diagonal under native author labels, no new mesh/retriangulation. Source surfaces isolated, not ordinary material render. All scores and original labels fixed.', 'actualResultSHA256':S(D/'result.json'),'actualCameraByNativeDomain':views,'actualFigureSHA256':{n:S(D/n)for n in ['actual-native-quad-pairing.jpg','actual-native-quad-detail.jpg']}},indent=2)+'\n')
