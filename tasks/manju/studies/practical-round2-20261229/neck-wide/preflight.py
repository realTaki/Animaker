"""Actual native body-side lower interface and 13 historical source-neck visible contour observations; no geometry fit."""
from pathlib import Path
import sys,json,hashlib,time
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;L=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_LONG_WORK}'));R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join
from strict_crossing_gate import cross_exact
from render_views import Camera,raster,clay
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();SRC=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));A=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_NECK_ADAPTIVE_WORK}/candidate-neck-bridge.glb'));assert sha(SRC)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'and sha(A)=='22900746add4c63830e63bf96ce3354977c944d39a525733fff26acf77cfaf7e'
M=PosedGLB(SRC);parts={p.name:p for p in M.parts()};roster={n:(a,j,pr)for a,j,n,pr in M.surfaces()};H='head/0';B='skin.shared-body-field/0';h=parts[H];b=parts[B];hp=M.array(roster[H][2]['attributes']['POSITION']);bp=M.array(roster[B][2]['attributes']['POSITION']);I=M.array(roster[H][2]['indices']).reshape(-1,3);J=M.array(roster[B][2]['indices']).reshape(-1,3)
P,ii=np.unique(hp,axis=0,return_inverse=True);ii=ii.reshape(-1);F=ii[I];old=np.load(L/'topology-preflight-private.npz');assert np.array_equal(P,old['P'])and np.array_equal(F,old['F']);remove=old['remove'];keep=old['keep'];hr=old['headRing'];represent=old['headRawRing'];assert len(remove)==72
# Existing true lower anatomical native body16 ring below the previous 1.304 body station; retains shoulder/trunk/arms and costume context.
cap=np.flatnonzero((bp[J][:,:,1]>1.295).any(1));bk=np.flatnonzero(~np.isin(np.arange(len(J)),cap));assert len(cap)==124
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
br=loops(bf)[0];assert len(br)==16 and len(loops(bf))==1
assert sorted(map(len,loops(hf)))==[24,36,36,72] and all(any(np.array_equal(v,u)for u in loops(hf))for v in loops(F))
oldCross=cross_exact(P,F,bp,J);newCross=cross_exact(P,hf,bp,bf);assert len(oldCross)==231 and len(newCross)==0 and set(oldCross[:,1])<=set(cap)
HQ=hp[represent];BQ=bp[br];origin=(HQ[:,[0,2]].mean(0)+BQ[:,[0,2]].mean(0))/2
def geoNormals(P,F):
 q=P[F];N=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);out=np.zeros_like(P)
 for j in range(3):np.add.at(out,F[:,j],N)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-30)
def ringinfo(Q,N):
 ang=np.arctan2(Q[:,0]-origin[0],Q[:,2]-origin[1]);dt=np.angle(np.exp(1j*(np.roll(ang,-1)-ang)));radius=Q[:,[0,2]]-origin;radius/=np.linalg.norm(radius,axis=1)[:,None];denom=(N[:,[0,2]]*radius).sum(1);slope=-N[:,1]/denom;assert denom.min()>.65 and abs(slope).max()<.95
 return {'count':len(Q),'actualBoundsMm':[list(Q.min(0)*1000),list(Q.max(0)*1000)],'alignedAnglePositiveNegative':[int((dt>0).sum()),int((dt<0).sum())],'areaXZmm2':float(abs(np.sum(Q[:,0]*np.roll(Q[:,2],-1)-Q[:,2]*np.roll(Q[:,0],-1)))*.5e6),'actualGeometricRadialDotMin':float(denom.min()),'actualRadialSlopeMinMax':[float(slope.min()),float(slope.max())]}
hi0,binfo=ringinfo(HQ,geoNormals(P,hf)[hr]),ringinfo(BQ,geoNormals(bp,bf)[br]);assert hi0['alignedAnglePositiveNegative']==[72,0]and binfo['alignedAnglePositiveNegative']==[0,16]
# Actual source observations confined to skin contacting actual background. No cloth-edge point is anatomical silhouette. Seen history split locked by alternating frames.
acq=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));a=np.load(acq);pre=json.load(open(acq.parent/'preflight.json'));frames=pre['frame_split']['shape_only_held'];assert frames==list(range(175,240,5));fit=frames[::2];held=frames[1::2];axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];scale=520/.273
ys=[1.34,1.335,1.33,1.325,1.32,1.31565,1.313,1.310,1.307,1.304,1.301,1.298,1.295,1.2925,1.29,1.2875,1.285]
# Exact RGB skin-color assay, evaluated only just inside actual outer foreground edge, with mask-inside and background support. Under cloth or uncertain reject.
def classify(rgb):
 R,G,B=rgb;return R>120 and R>G+20 and G>B-15 and R>B+20
rows=[]
for f in frames:
 ind=int(np.flatnonzero(a['frames']==f)[0]);rgb=a['rgb'][ind];mask=a['mask'][ind]
 for y0 in ys:
  y=int(round(top+(1.61064-y0)*scale));Y=1.61064-(y-top)/scale;xs=np.flatnonzero(mask[y]);assert len(xs)
  for side,x in [('L',int(xs[0])),('R',int(xs[-1]))]:
   sign=1 if side=='L' else -1;inside=x+sign*np.arange(4,8);outside=x-sign*np.arange(2,6);p=rgb[y,inside].astype(float).mean(0);insideOk=bool(mask[y,inside].all()and not mask[y,outside].any());skin=bool(classify(p));accept=insideOk and skin
   rows.append({'sourceFrame':f,'split':'fit'if f in fit else 'historic-held','yawDeg':float(a['yaw'][f]),'actualPixelRow':y,'worldYAtExactPixelCenter':Y,'nominalY':y0,'side':side,'actualOuterEdgeX':x,'actualInsideMeanRGB':p.tolist(),'actualInsideOutsideMaskSupport':insideOk,'observedSkinToBackgroundCandidate':accept,'newNeckRegionObservation':bool(accept and Y<1.31565 and Y>1.2931),'scope':'actual skin adjacent to background; upper fixed source/head not fit'if accept else 'outer foreground edge is garment/uncertain, no anatomical observation'})
# Evidence board fixed raw source crop, true accepted skin-background boundary marks and unknown garment edges, no false hidden contour line.
W,Ht=320,240;im=Image.new('RGB',(5*W,3*(Ht+26)+65),'white');d=ImageDraw.Draw(im);fnt=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',15);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',21);d.text((8,7),'Actual historical Manju neck observations: green true visible skin/background; orange excluded cloth/uncertain',font=bold,fill='black');d.text((8,35),'Only green marks below preserved head rim and above actual new body ring qualify; no hidden clavicle measurement.',font=fnt,fill='#405066')
for j,f in enumerate(frames):
 i=int(np.flatnonzero(a['frames']==f)[0]);x0,y0=143,540;tile=Image.fromarray(a['rgb'][i]).crop((x0,y0,x0+W,y0+Ht));dr=ImageDraw.Draw(tile)
 for r in rows:
  if r['sourceFrame']!=f:continue
  x=r['actualOuterEdgeX']-x0;y=r['actualPixelRow']-y0
  if not(0<=x<W and 0<=y<Ht):continue
  color='#2abf72'if r['observedSkinToBackgroundCandidate']else'#f09337';dr.ellipse((x-3,y-3,x+3,y+3),fill=color)
 xx=j%5*W;yy=65+j//5*(Ht+26);im.paste(tile,(xx,yy));d.text((xx+3,yy+Ht+3),f'f{f} {a["yaw"][f]-360:+.1f}° / '+('fit'if f in fit else 'historic held'),font=fnt,fill='#18202b')
im.save(D/'source-skin-observations.jpg',quality=94)
np.savez_compressed(D/'topology-preflight-private.npz',P=P,F=F,ii=ii,remove=remove,keep=keep,headRing=hr,headRawRing=represent,bodyCap=cap,bodyRing=br,bodyKeep=bk,polarOriginXZ=origin)
rec={'originalNativeSHA256':sha(SRC),'previousAdaptiveNativeSHA256':sha(A),'sourceAcquisitionSHA256':sha(acq),'historicalSplitFitFrames':fit,'historicalSplitHeldFrames':held,'actualSourceGauge':{'axisRawX':axis,'crownRawY':top,'pixelsPerM':scale},'actualHeadCapRemovedT':len(remove),'actualHeadRetainedT':len(keep),'actualBodyUpperNeckRemovedT':len(cap),'actualBodyRetainedT':len(bk),'truePriorHeadBodyStrictPairs':len(oldCross),'trueOpenRemainingHeadBodyStrictPairs':len(newCross),'headRing':hi0,'bodyRing':binfo,'nativeAxialGapMinMaxMm':[float((HQ[:,1].min()-BQ[:,1].max())*1000),float((HQ[:,1].max()-BQ[:,1].min())*1000)],'nativeRimAreaRatioHeadToBody':hi0['areaXZmm2']/binfo['areaXZmm2'],'actualCommonPolarOriginXZ':origin.tolist(),'actualAllOuterEdgeObservationRows':rows,'actualSourceNewNeckEligiblePerSplit':{k:sum(x['split']==k and x['newNeckRegionObservation']for x in rows)for k in ('fit','historic-held')},'actualSourceNewNeckEligibleUniqueFrames':{k:sorted(set(x['sourceFrame']for x in rows if x['split']==k and x['newNeckRegionObservation']))for k in ('fit','historic-held')},'actualSourceNewNeckEligibleUniqueRows':{k:sorted(set(x['nominalY']for x in rows if x['split']==k and x['newNeckRegionObservation']))for k in ('fit','historic-held')},'actualSourceObservationBoardSHA256':sha(D/'source-skin-observations.jpg'),'privateSHA256':sha(D/'topology-preflight-private.npz'),'elapsedSeconds':time.monotonic()-T,'scope':'Actual source RGB/foreground derived, each witnessed skin-background candidate on existing historical projected outer edge; cloth/uncertain excluded. True visible one-side observations do not ascertain hidden cross section. Lower ring native shape prior and hidden rear/side continuation unobserved. No fit/candidate/held score.'}
(D/'preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k!='actualAllOuterEdgeObservationRows'},indent=2))
