"""Post-freeze independent-source-only geometry and native shape compatibility."""
import os
from acquire import *
from collections import Counter
from scipy.ndimage import binary_erosion,distance_transform_edt,binary_dilation
from scipy.stats import qmc
from scipy.spatial import cKDTree
from strict_crossing_gate import exact,cross_exact,mesh
from tiny_glb import write
import time
from PIL import Image,ImageDraw,ImageFont
fix=json.loads((W/'candidate-freeze.json').read_text());A=np.load(W/'candidate-A.npz');B=np.load(W/'candidate-B.npz')
assert sha((W/'candidate-A.npz').read_bytes())==fix['actualCandidate']['A']['candidateSHA'] and sha((W/'candidate-B.npz').read_bytes())==fix['actualCandidate']['B']['candidateSHA']
assert np.array_equal(A['P'],B['P']) and np.array_equal(A['I'],B['I'])
g,e,s=original();P,T=g['P'],g['T'];hidx=np.unique(T[~e]);ei=np.unique(T[e]);H,HT=P[hidx],np.searchsorted(hidx,T[~e]);E,ET=P[ei],np.searchsorted(ei,T[e]);U,IT=A['P'],A['I'];q=np.load(W/'inputs/host.npz')
assert np.array_equal(q['P'],H) and np.array_equal(q['T'],HT)
# closest point on each actual triangle, exact Euclidean plane/interior or edge segment.
def closest(queries,P,T):
 tri=P[T];a,b,c=tri[:,0],tri[:,1],tri[:,2]
 v=b-a;w=c-a;vv=(v*v).sum(1);ww=(w*w).sum(1);vw=(v*w).sum(1);den=vv*ww-vw*vw
 results=[]
 for m in range(0,len(queries),128):
  X=queries[m:m+128];d=X[:,None]-a[None];dv=(d*v).sum(2);dw=(d*w).sum(2)
  u=np.divide(dv*ww-dw*vw,den,out=np.zeros_like(dv),where=den>1e-22);t=np.divide(dw*vv-dv*vw,den,out=np.zeros_like(dw),where=den>1e-22)
  bary=np.stack([1-u-t,u,t],axis=2);p=np.einsum('qti,tij->qtj',bary,tri);ds=((p-X[:,None])**2).sum(2)
  ds[(bary.min(2)<0)|(den[None]<=1e-22)]=np.inf
  for j,k in [(0,1),(1,2),(2,0)]:
   z=tri[:,k]-tri[:,j];D=X[:,None]-tri[None,:,j];l=(z*z).sum(1)
   w1=np.clip(np.divide((D*z).sum(2),l,out=np.zeros(D.shape[:2]),where=l>1e-22),0,1);pt=tri[None,:,j]+w1[:,:,None]*z
   dist=((pt-X[:,None])**2).sum(2);choose=dist<ds
   bw=np.zeros_like(bary);bw[:,:,j]=1-w1;bw[:,:,k]=w1
   bary[choose]=bw[choose];ds[choose]=dist[choose]
  t=ds.argmin(1);row=np.arange(len(X));results.extend(zip(t,bary[row,t],np.sqrt(ds[row,t])))
 i,b,d=zip(*results);return np.array(i),np.array(b),np.array(d)
def areas(P,T):return np.linalg.norm(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]),axis=1)/2
def sample(P,T,N=8192):
 pts=qmc.Sobol(3,scramble=False).random_base2(int(np.log2(N)));a=areas(P,T);k=np.searchsorted(np.cumsum(a)/a.sum(),pts[:,0],side='right')
 u=np.sqrt(pts[:,1]);b=np.c_[1-u,u*(1-pts[:,2]),u*pts[:,2]]
 return np.einsum('ni,nij->nj',b,P[T[k]])
def stats(d):
 d=np.asarray(d)*1000
 return {'meanMm':float(d.mean()),'medianMm':float(np.median(d)),'p95Mm':float(np.quantile(d,.95)),'maxMm':float(d.max())}
def geometry(P,T):
 d=Counter(tuple(sorted((int(a),int(b))))for t in T for a,b in zip(t,np.roll(t,-1)))
 direction=Counter((int(a),int(b))for t in T for a,b in zip(t,np.roll(t,-1)))
 ar=areas(P,T)
 return {'V':len(P),'T':len(T),'Euler':len(np.unique(T))-len(d)+len(T),'boundary':sum(x==1 for x in d.values()),'nonmanifold':sum(x>2 for x in d.values()),'sameDirected':sum(x>1 for x in direction.values()),'degenerate':int((ar<1e-12).sum()),'signedVolumeM3':float((P[T[:,0]]*np.cross(P[T[:,1]],P[T[:,2]])).sum()/6),'selfStrict':len(exact(P.astype(float),T,np.ones(len(T),bool)))}
def area_norm(P,T):
 N=np.zeros_like(P);n=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
 for k in range(3):np.add.at(N,T[:,k],n)
 return N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30)
def maskmetric(a,b):
 ea=a&~binary_erosion(a);eb=b&~binary_erosion(b)
 d=None if not ea.any() or not eb.any() else float((distance_transform_edt(~ea)[eb].mean()+distance_transform_edt(~eb)[ea].mean())/2)
 return {'iou':float((a&b).sum()/max((a|b).sum(),1)),'meanBoundaryPx360':d,'actualVisiblePx':int(a.sum()),'candidateVisiblePx':int(b.sum())}
def draw(P,T,sel,cam,wire=False):
 Q=cam(P);hit,b,dep=raster(Q,T,cam.size,one_sided=False);ok=hit>=0;ear=ok&sel[np.maximum(hit,0)]
 rgb=clay(P,T,hit,cam)
 # geometric smooth normals in both for clean curvature comparison, not author N.
 N=area_norm(P,T);nn=(N[T[hit[ok]]]*b[ok][:,:,None]).sum(1)@cam.axes.T;nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9);nn=np.where(nn[:,2:]>0,nn,-nn)
 shade=.35+.65*np.clip(nn@np.array([-.42,.50,.76]),0,1);rgb[ok]=(shade[:,None]*np.array([224,219,212])).astype(np.uint8)
 if wire:rgb[visible_edges(Q,T,dep,cam.span*.0012)]=[67,85,102]
 return rgb,ear
def combo(H,HT,U,IT):return np.vstack([H,U]),np.vstack([HT,IT+len(H)]),np.arange(len(HT)+len(IT))>=len(HT)
st=time.monotonic();src2=sample(E,ET);can2=sample(U,IT)
sd=stats(closest(src2,U,IT)[2]);cd=stats(closest(can2,E,ET)[2])
mid,wb,dist=closest(U,E,ET);source_height=float(np.ptp(E[:,1]))
# source-independent actual source-side chart stations. Midpoint of manually traced outer
# polygon in y at 10–90% of its manually observed height, ray along x.
marks=json.loads((W/'train/marks.json').read_text());loop=np.array(marks['outer'])
def xdepth(P,T,y,z):
 tri=P[T];a,b,c=tri[:,0,1:],tri[:,1,1:],tri[:,2,1:];d=np.array([y,z])-a;v=b-a;w=c-a;den=v[:,0]*w[:,1]-v[:,1]*w[:,0]
 ok=np.abs(den)>1e-15;u=np.divide(d[:,0]*w[:,1]-d[:,1]*w[:,0],den,out=np.zeros(len(den)),where=ok);v0=np.divide(v[:,0]*d[:,1]-v[:,1]*d[:,0],den,out=np.zeros(len(den)),where=ok)
 ok&=(u>=-1e-9)&(v0>=-1e-9)&(u+v0<=1+1e-9)
 X=P[T[:,0],0]+u*(P[T[:,1],0]-P[T[:,0],0])+v0*(P[T[:,2],0]-P[T[:,0],0])
 return None if not ok.any() else [float(X[ok].min()),float(X[ok].max())]
section=[]
for sy in np.linspace(loop[:,1].min()+.1*np.ptp(loop[:,1]),loop[:,1].max()-.1*np.ptp(loop[:,1]),10):
 lo,hi=loop,np.roll(loop,-1,axis=0);ok=(lo[:,1]>sy)!=(hi[:,1]>sy);xs=lo[ok,0]+(sy-lo[ok,1])*(hi[ok,0]-lo[ok,0])/(hi[ok,1]-lo[ok,1]);sx=(xs.min()+xs.max())/2
 y=CTR[1]-(sy-180)*SPAN/360;z=CTR[2]-(sx-180)*SPAN/360
 a,b=xdepth(E,ET,y,z),xdepth(U,IT,y,z)
 section.append({'xy':[float(sx),float(sy)],'actualXBoundsM':a,'candidateXBoundsM':b,'outerDepthAbsMm':None if a is None or b is None else float(abs(a[1]-b[1])*1000),'thicknessAbsMm':None if a is None or b is None else float(abs((a[1]-a[0])-(b[1]-b[0]))*1000)})
# Actual contacts: all native source ear vs unmodified host; candidate cap and first
# collar only intended attachment zone (first 32 strip faces + last16 cap). All remaining faces diagnostic off-root.
keys=['ears_long','ears_Large','ears_mini','ears_big','ears_OFF']
# Post-freeze explicitly oracle-assisted donor delta/weight transfer, not 2D fitting.
src=[g['shapes'][k][ei] for k in keys];host=[g['shapes'][k][hidx]for k in keys]
delta=[np.einsum('ni,nij->nj',wb,d[ET[mid]])for d in src]
sys.path.insert(0,os.environ['ANIMAKE_HEAD_OPT_HELPERS'])
from opt_head import load
nv=load('Akane');weights=nv['wei'][ei];cw=np.einsum('ni,nij->nj',wb,weights[ET[mid]])
states=[];root=(np.arange(len(IT))<32)|(np.arange(len(IT))>=len(IT)-16)
for k,w in [('neutral',0.)]+[(k,w)for k in keys for w in [.5,1.]]:
 j=keys.index(k)if k in keys else 0
 a=E+w*src[j];b=U+w*delta[j];h=H+w*host[j]
 sa=cross_exact(a,ET,h,HT);sb=cross_exact(b,IT,h,HT)
 pa,ta,oa=combo(h,HT,a,ET);pb,tb,ob=combo(h,HT,b,IT)
 cam=camera(45,0);m1=draw(pa,ta,oa,cam)[1];m2=draw(pb,tb,ob,cam)[1]
 states.append({'state':k,'weight':w,'nativeEarTopology':geometry(a,ET),'reconstructedEarTopology':geometry(b,IT),'sourceCrossHost':len(sa),'candidateCrossHost':len(sb),'candidateOffRootCrossHost':int((~root[sb[:,0]]).sum()),'nativeVsCandidateVisible45':maskmetric(m1,m2)})
 print(k,w,states[-1]['sourceCrossHost'],states[-1]['candidateCrossHost'],states[-1]['candidateOffRootCrossHost'],states[-1]['reconstructedEarTopology']['selfStrict'],flush=True)
# Morph-capable local diagnostic standard GLB. Preserve exact host indexed P/I and
# every stored source host delta in 5 selected channels. Clay proxy; do not claim source textures or armature.
mat=[{'name':'actual diagnostic clay','doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.82,.79,.75,1],'roughnessFactor':.82,'metallicFactor':0.}}]
def part(name,P,T,d):
 return {'name':name,'weights':[0.]*len(keys),'extras':{'targetNames':keys},'primitives':[{'attributes':{'POSITION':P,'NORMAL':area_norm(P,T)},'indices':T.reshape(-1),'material':0,'targets':[{'POSITION':v}for v in d]}]}
out=W/'candidate-A-equals-B-head-diagnostic.glb'
write(out,[{'name':'Frozen_Head_Remainder','mesh':0},{'name':'Reconstructed_PosX_Ear','mesh':1}],[part('Frozen_Head_Remainder',H,HT,host),part('Reconstructed_PosX_Ear',U,IT,delta)],materials=mat)
for name,P,T,ds in [('Frozen_Head_Remainder',H,HT,host),('Reconstructed_PosX_Ear',U,IT,delta)]:
 _,p,t,_=mesh(out,name,0); assert np.array_equal(p,P.astype('f4').astype(float))and np.array_equal(t,T)
 for j,k in enumerate(keys):
  _,p,t,_=mesh(out,name,0,{k:1.});assert np.array_equal(p,P.astype('f4').astype(float)+ds[j].astype('f4').astype(float))
# Actual held render against frozen source; original source-specific source masks are
# from full indexed native donor; candidate remainder exact triangle tuples.
S=360;rs=[];Pnew,Tnew,sel=combo(H,HT,U,IT)
pa,ta,oa=combo(H,HT,E,ET)
for y,p in TRAIN+HELD:
 c=camera(y,p);name=label(y,p);origin,originalMask=draw(pa,ta,oa,c);new,newMask=draw(Pnew,Tnew,sel,c)
 path=W/('train' if (y,p) in TRAIN else 'held')/f'{name}-ear.png';assert np.array_equal(originalMask,np.asarray(Image.open(path))>0)
 row={'view':name,'train':(y,p)in TRAIN,'metrics':maskmetric(originalMask,newMask)}
 rs.append(row)
# True geometry board on fixed 0,45,90,115,150,180 views, exact source and actual candidate.
angles=[(0,0),(45,0),(90,0),(115,0),(150,0),(180,0)]
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);small=ImageFont.truetype(font,13)
s=270;board=Image.new('RGB',(s*6,(s+21)*4+68),'#eeeae2');d=ImageDraw.Draw(board)
d.text((9,3),'Akane PC | actual known source → one local pinna replacement',font=F,fill='#25435a')
d.text((9,29),'A front/side and B + oblique/root chose identical geometry; all other parts exact. Geometric clay & actual visible wire.',font=small,fill='#25435a')
for i,(y,p) in enumerate(angles):
 d.text((s*i+6,49),f'{y}° | '+('train'if(y,p)in TRAIN else 'held'),font=small,fill='#25435a')
 c=camera(y,p)
 for j,(PP,TT,SS,which) in enumerate([(pa,ta,oa,'Original'),(Pnew,Tnew,sel,'A=B')]):
  for k in range(2):
   img,_=draw(PP,TT,SS,c,bool(k));yy=65+(2*j+k)*(s+21);board.paste(Image.fromarray(img).resize((s,s)),(s*i,yy));d.text((s*i+5,yy+s+3),f'{which} '+('wire'if k else 'clay'),font=small,fill='#25435a')
board.save(W/'actual-local-ear-source-candidate.jpg',quality=92)
# Enlarged exact ear region common crop (visible source mask union candidate) at seen oblique, true side and held.
angles=[(0,0),(45,0),(90,0),(115,0),(150,0)]
s=250;board=Image.new('RGB',(s*len(angles),(s+24)*3+64),'#eeeae2');d=ImageDraw.Draw(board)
d.text((9,4),'Only the +X pinna changes | true local geometry and visible-ID boundary',font=F,fill='#25435a')
d.text((9,29),'Red original / cyan candidate. This is not a 3D source-ear reconstruction pass.',font=small,fill='#25435a')
for i,(y,p) in enumerate(angles):
 c=camera(y,p);x,a=draw(pa,ta,oa,c);q,b=draw(Pnew,Tnew,sel,c)
 both=np.argwhere(a|b);lo=np.maximum(both.min(0)-9,0);hi=np.minimum(both.max(0)+10,360);T0=np.zeros_like(x);T0[:]=[245,244,240];T0[a&~binary_erosion(a)]=[224,47,46];T0[b&~binary_erosion(b)]=[20,189,215]
 for j,img in enumerate([x,q,T0]):
  crop=Image.fromarray(img[lo[0]:hi[0],lo[1]:hi[1]]);crop.thumbnail((s,s),Image.Resampling.NEAREST) if max(crop.size)>s else None
  fac=min(s/crop.width,s/crop.height);crop=crop.resize((int(crop.width*fac),int(crop.height*fac)),Image.Resampling.NEAREST)
  yy=64+j*(s+24);board.paste(crop,(s*i+(s-crop.width)//2,yy+(s-crop.height)//2));d.text((s*i+6,yy+s+3),['Actual original','A=B replacement','True 2D overlap'][j],font=small,fill='#25435a')
 d.text((s*i+6,48),f'{y}°',font=small,fill='#25435a')
board.save(W/'actual-local-ear-closeup.jpg',quality=92)
res={'elapsedEvalSec':time.monotonic()-st,'primarySameAandB':True,'sourceEarGeo':geometry(E,ET),'candidateEarGeo':geometry(U,IT),'originalEarHeightMm':source_height*1000,'sourceToCandidate':sd,'candidateToSource':cd,'sectionRows':section,'viewRows':rs,'nativeOracleTransfer':{'scope':'post-freeze exact per-ear source nearest-surface barycentric interpolation; not an inferred or native rig replacement','mappingDistance':stats(dist),'candidateWeightsMaxSumDiscrepancy':float(abs(cw.sum(1)-1).max()),'sourceActiveWeightColumns':int((weights.max(0)>1e-8).sum()),'candidateActiveWeightColumns':int((cw.max(0)>1e-8).sum()),'states':states},'hostRawCompactPIExact':True,'actualGLB':{'SHA':sha(out.read_bytes()),'nativeReader5ShapeKeysExactFloat32':True,'PITriangleReadbackExact':True,'scope':'diagnostic indexed head only; geometry and 5 shape keys; no native armature/UV/texture copied'},'gates':{'relativeBvsAImprovement':False,'sameCandidate':True,'physical':False,'art':'pending visual, no promotion'},'boardSha':{p.name:sha(p.read_bytes())for p in [W/'actual-local-ear-source-candidate.jpg',W/'actual-local-ear-closeup.jpg']}}
(W/'evaluation-receipt.json').write_text(json.dumps(res,indent=2)+'\n')
print('actual',sd,cd,geometry(U,IT), 'held',[(r['view'],r['metrics'])for r in rs if not r['train']],flush=True)
