"""Read-only local underside-cap/body-side native cut qualification; actual old role only."""
from pathlib import Path
import sys,json,hashlib,time
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import cross_exact
from render_views import Camera,raster,clay
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();SRC=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));FAILED=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_WORK}/candidate-neck-bridge.glb'))
assert sha(SRC)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
assert sha(FAILED)=='52f5794321b51d93734b6a83ef264d3099247b48c4951537db4c4985c6468680'
M=PosedGLB(SRC);parts={p.name:p for p in M.parts()};roster={n:(a,j,pr)for a,j,n,pr in M.surfaces()};H='head/0';B='skin.shared-body-field/0'
h=parts[H];b=parts[B];hp=M.array(roster[H][2]['attributes']['POSITION']);bp=M.array(roster[B][2]['attributes']['POSITION']);I=M.array(roster[H][2]['indices']).reshape(-1,3);J=M.array(roster[B][2]['indices']).reshape(-1,3)
P,ii=np.unique(hp,axis=0,return_inverse=True);ii=ii.reshape(-1);F=ii[I]
assert np.max(abs(h.points-hp))<1e-7 and np.max(abs(b.points-bp))<1e-7
# Preserve native upper neck entirely: remove only planar bottom-cap triangle rows, not sidewall.
remove=np.flatnonzero((P[F][:,:,1]<1.315651).all(1));keep=np.flatnonzero(~np.isin(np.arange(len(F)),remove));assert len(remove)==72
# Body-side below original head cap. The first existing 16-vertex shoulder/neck station near y1.304 is isolated from upper 16-row at1.320 and lower shoulder rows <1.294. Cut by this measured vertex interval, no split faces.
cap=np.flatnonzero((bp[J][:,:,1]>1.31).any(1));bk=np.flatnonzero(~np.isin(np.arange(len(J)),cap));assert len(cap)==92
hf=F[keep];bf=J[bk]
def loops(f):
 e=defaultdict(list)
 for t in f:
  for u,v in zip(t,np.roll(t,-1)):e[tuple(sorted((int(u),int(v))))].append((int(u),int(v)))
 assert all(len(v)<=2 and not(len(v)==2 and v[0]==v[1])for v in e.values())
 nx={u:v for l in e.values()if len(l)==1 for u,v in l};left=set(nx);res=[];assert len(nx)==sum(len(l)==1 for l in e.values()) and set(nx)==set(nx.values())
 while left:
  u=min(left);l=[u];v=nx[u]
  while v!=u:l.append(v);v=nx[v];assert len(l)<=len(left)
  left-=set(l);res.append(np.array(l))
 return res
old=loops(F);new=loops(hf);remaining=[v for v in new if not any(np.array_equal(v,u)for u in old)];assert sorted(map(len,old))==[24,36,36] and len(remaining)==1 and len(remaining[0])==72 and all(any(np.array_equal(v,u)for u in new)for v in old)
hr=remaining[0];br=loops(bf)[0];assert len(br)==16 and len(loops(bf))==1
# Raw existing physical P/J/W duplicates on head native rim, choose representative in retained actual triangles. No forced weight transfer from independent skin/bind.
weights=M.array(roster[H][2]['attributes']['WEIGHTS_0']);bones=M.array(roster[H][2]['attributes']['JOINTS_0']);hk=I[keep];represent=[];diff=0.
for ix in hr:
 rr=np.unique(hk[ii[hk]==ix]);assert len(rr);represent.append(int(rr.min()));w=np.zeros((len(rr),len(M.doc['skins'][0]['joints'])))
 for j,k in enumerate(rr):np.add.at(w[j],bones[k].astype(int),weights[k])
 diff=max(diff,float(np.max(abs(w-w[0]))))
assert diff<1e-7 and np.array_equal(hp[represent],P[hr])
assert not set(F[remove].ravel())&set(np.concatenate(old))
assert bp[br,1].max()<hp[represent,1].min()
oldCross=cross_exact(P,F,bp,J);newCross=cross_exact(P,hf,bp,bf);assert len(oldCross)==231 and len(newCross)==0 and set(oldCross[:,1])<=set(cap),('actual contact not fully removed body-side',len(newCross))
# Inspect actual native radial endpoint normals and shape progression, explicitly compare original source-shaped nearby neck cross sections.
HQ=hp[represent];BQ=bp[br];origin=(HQ[:,[0,2]].mean(0)+BQ[:,[0,2]].mean(0))/2
axisOrigin=origin
def ringinfo(Q):
 ang=np.arctan2(Q[:,0]-origin[0],Q[:,2]-origin[1]);dt=np.angle(np.exp(1j*(np.roll(ang,-1)-ang)))
 xzarea=abs(np.sum(Q[:,0]*np.roll(Q[:,2],-1)-Q[:,2]*np.roll(Q[:,0],-1)))/2
 return dict(count=len(Q),actualBoundsM=[Q.min(0).tolist(),Q.max(0).tolist()],radialAnglePositiveNegative=[int((dt>0).sum()),int((dt<0).sum())],areaXZmm2=float(xzarea*1e6),edgeLenMm=np.percentile(np.linalg.norm(np.roll(Q,-1,axis=0)-Q,axis=1)*1000,[0,50,100]).tolist())
hinfo,binfo=ringinfo(HQ),ringinfo(BQ);assert hinfo['radialAnglePositiveNegative']==[72,0] and binfo['radialAnglePositiveNegative']==[0,16]
def geoNormals(P,F):
 q=P[F];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);out=np.zeros_like(P)
 for j in range(3):np.add.at(out,F[:,j],N)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-30)
def derivatives(Q,N):
 radial=Q[:,[0,2]]-origin;radial/=np.linalg.norm(radial,axis=1)[:,None];denom=(N[:,[0,2]]*radial).sum(1);deriv=-N[:,1]/denom;assert np.min(denom)>.45 and max(abs(deriv))<.8;return dict(radialDotMin=float(denom.min()),radiusDerivativeDyMinMax=[float(deriv.min()),float(deriv.max())])
hinfo['actualEndpointSlope']=derivatives(HQ,geoNormals(P,hf)[hr]);binfo['actualEndpointSlope']=derivatives(BQ,geoNormals(bp,bf)[br])
sections={}
for tag,Q,T0,ys in [('head',P,F,[1.32,1.325,1.33,1.335]),('body',bp,J,[1.29,1.295,1.30,1.305,1.31,1.315,1.32,1.325,1.33])]:
 L=[]
 for y in ys:
  q=Q[T0];vlist=[]
  for a,c in ((0,1),(1,2),(2,0)):
   v=q[:,a];w=q[:,c];mask=(v[:,1]-y)*(w[:,1]-y)<0;vlist.append(v[mask]+((y-v[mask,1])/(w[mask,1]-v[mask,1]))[:,None]*(w[mask]-v[mask]))
  a=np.concatenate(vlist);L.append({'sourceNativeY':y,'rawEdgeIntersectionCount':len(a),'horizontalBoundsM':[a.min(0).tolist(),a.max(0).tolist()],'widthDepthMm':((a.max(0)-a.min(0))[[0,2]]*1000).tolist()})
 sections[tag]=L
# Actual old geometry and exact remaining open band, not any candidate. Fixed historical view cameras.
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));frames=[0,45,70,90,138];WT,HT=315,340;font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',23)
im=Image.new('RGB',(5*WT,2*(HT+26)+55),'white');draw=ImageDraw.Draw(im);draw.text((8,8),'Native Manju neck | red only old cap/body-side neck removed; blue retained head72; green retained body16',font=bold,fill='#18202b')
ps=[h,b];pts,tri,o=join(ps);maskT=np.r_[remove,len(h.triangles)+cap];k0=np.ones(len(tri),bool);k0[maskT]=False
for i,f in enumerate(frames):
 yaw=float(acq['yaw'][f]);c=Camera([0,1.365,0],.23,yaw,0,(HT,WT));p2=c(pts);owner,_,_=raster(p2,tri,(HT,WT),np.array([not v.two_sided for v in ps])[o]);img=clay(pts,tri,owner,c);mask=np.isin(owner,maskT);img[mask]=(.33*img[mask]+.67*np.array([241,61,73])).astype('uint8')
 for j,tile in enumerate([Image.fromarray(img),Image.fromarray(clay(pts,tri[k0],raster(p2,tri[k0],(HT,WT),np.array([not v.two_sided for v in ps])[o][k0])[0],c))]):
  d=ImageDraw.Draw(tile)
  for Q,col in [(HQ,'#1284e5'),(BQ,'#168e43')]:
   xy=c(Q)[:,:2];d.line([tuple(v)for v in np.r_[xy,xy[:1]]],fill=col,width=3)
  y0=55+j*(HT+26);im.paste(tile,(i*WT,y0));draw.text((i*WT+4,y0+HT+4),f'{yaw:+.1f}°  '+('original actual' if j==0 else 'actual open rims (no connector)'),font=font,fill='#18202b')
im.save(D/'actual-neck-support-preflight.jpg',quality=94)
np.savez_compressed(D/'topology-preflight-private.npz',P=P,F=F,ii=ii,remove=remove,keep=keep,headRing=hr,headRawRing=np.asarray(represent),bodyCap=cap,bodyRing=br,bodyKeep=bk,polarOriginXZ=origin)
rec={'originalNativeSHA256':sha(SRC),'originalFailedBridgeSHA256':sha(FAILED),'actualHeadCapRemovedT':len(remove),'actualHeadRetainedT':len(keep),'actualBodyUpperNeckRemovedT':len(cap),'actualBodyRetainedT':len(bk),'originalActualContactCrosses':len(oldCross),'retainedOpenHeadBodyCrosses':len(newCross),'allOldContactBodyFaceIDsRemoved':True,'oldEyeMouthBoundariesExact':[24,36,36],'headRing':hinfo,'bodyRing':binfo,'actualNativeRimAreaRatioHeadToBody':hinfo['areaXZmm2']/binfo['areaXZmm2'],'actualMinimumGapMm':float((HQ[:,1].min()-BQ[:,1].max())*1000),'actualMaxEffectiveWeightDuplicateError':diff,'actualCommonPolarOriginXZ':origin.tolist(),'nativeObservedSections':sections,'privateSHA256':sha(D/'topology-preflight-private.npz'),'boardSHA256':sha(D/'actual-neck-support-preflight.jpg'),'elapsedSeconds':time.monotonic()-T,'scope':'Exact native old lower neck sidewall is retained. Actual body upper neck and only original planar head underside removed, no candidate or held evaluation. Native role geometry is shape prior, not actual film truth.'}
(D/'topology-preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k!='nativeObservedSections'},indent=2))
