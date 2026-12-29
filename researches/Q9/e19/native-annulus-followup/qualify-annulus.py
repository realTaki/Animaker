"""Actual source-only two native shoulder cuffs and calibrated visible depth support.
Separate physical evaluator truth; no candidate vertices/hidden target interior in fitter input.
"""
from pathlib import Path
import sys,json,hashlib,time,collections
import numpy as np
from scipy.ndimage import binary_erosion
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent
# exact common source topology helper preflight, read only definition section
exec((D/'inspect-annulus.py').read_text().split('# Scan limited candidate')[0],globals())
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
Q=P[F];S=group((Q[:,:,0]>=.085).all(1)&(Q[:,:,0]<=.209).all(1)&(Q[:,:,1]>=.97).all(1),np.array([.17,1.12,0]))
stats,loops=topology(S);loops=sorted(loops,key=lambda i:P[i,0].mean());assert stats['T']==216 and stats['V']==126 and stats['Euler']==0 and [len(l)for l in loops]==[25,11]and not stats['badBoundary']and not stats['nonmanifold']and stats['unweightedRawV']==0
# Endpoints follow actual original directed halfedges. Preserve raw positions, rig and weights.
W=src['W'];u,iv=np.unique(F[S],return_inverse=True);vv=np.unique(F[~S]);assert np.all(src['validWeightRows'][u])
ids0=np.searchsorted(u,loops[0]);ids1=np.searchsorted(u,loops[1]);A=P[loops[0]];B0=P[loops[1]]
ev=D/'eval-private';obs=D/'observation';ev.mkdir(exist_ok=False);obs.mkdir(exist_ok=False)
np.savez_compressed(ev/'true-native-patch.npz',P=P[u]-origin,F=iv.reshape(-1,3),W=W[u],nativeVertexIDs=u,nativeFaceIDs=np.flatnonzero(S),cuff0=ids0,cuff1=ids1)
# Native exact unaffected outer body full rest geometry; original nonfinite hand weights not repaired or exported.
# All context faces with valid weights are eligible for pose/local collision checks; original invalid rows remain unchanged.
np.savez_compressed(ev/'true-native-context.npz',P=P,F=F[~S],nativeFaceIDs=np.flatnonzero(~S),W=W,validWeightRows=src['validWeightRows'])
np.savez_compressed(obs/'rim-rig.npz',rim0=A-origin,rim1=B0-origin,W0=W[loops[0]],W1=W[loops[1]],bind=src['bind'],parent=src['parent'],joints=src['joints'],origin=origin)
# Actual exterior boundary-neighbor facet; derive from same original native triangle topology.
ed={}
for i,f in enumerate(F):
 if S[i]:continue
 for a,b in zip(f,np.roll(f,-1)):ed.setdefault(tuple(sorted((int(a),int(b)))),[]).append(i)
adj=[]
for l in loops:
 for a,b in zip(l,np.roll(l,-1)):
  q=ed[tuple(sorted((int(a),int(b))))];assert len(q)==1;adj.append(q[0])
adj=np.array(adj)
# Geometry-derived native true directed facet normals from ORIGINAL source geometry.
cr=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);areas=np.linalg.norm(cr,axis=1);norm=cr/np.maximum(areas[:,None],1e-30)
# Wide calibrated multi-view observation; exact source-only cameras selected prospectively, held distinct and not captured here.
train=[(0,0),(180,0),(30,45),(150,45),(30,-45),(150,-45)]
held=[(20,-65),(160,20),(-35,25),(65,-20),(115,60)]
span=.25;res=640;capt={};cover=np.zeros(len(F),bool);vc=np.zeros((len(adj),len(train)),int)
# Source rendering full context; eroded owner mask avoids shared boundary leakage.
for i,(yaw,pitch) in enumerate(train):
 _,cl,wi,own,depth,face=render.render(P-origin,F,yaw,pitch,span,res,owner=S.astype('i4'))
 m=binary_erosion(own==1,iterations=2);allcount=np.bincount(face[face>=0],minlength=len(F));good=norm@render.basis(yaw,pitch)[:,2]>=.20
 chosen=face[m];valid=good[chosen];ys,xs=np.where(m);m[ys[~valid],xs[~valid]]=False
 count=np.bincount(face[m],minlength=len(F));visible=(count>=4)&S;cover|=visible
 vc[:,i]=np.where(good[adj],allcount[adj],0)
 # Release only visible actual P and normals from raster, no source face/vertex IDs.
 yy,xx=np.where(m);assert len(xx)>=1000
 jj=np.linspace(0,len(xx)-1,min(850,len(xx)),dtype=int);yy,xx=yy[jj],xx[jj]
 actual=np.c_[((xx+.5)-res/2)*span/res,-((yy+.5)-res/2)*span/res,depth[yy,xx]]@render.basis(yaw,pitch).T
 normal=norm[face[yy,xx]]
 np.savez_compressed(obs/f'visible-{i}.npz',P=actual,N=normal,pixelYX=np.c_[yy,xx],mask=m)
 # Source views with true patch owner and cuff paths; do not publish raw source model.
 im=np.stack([cl]*3,-1);im[own==1,0]=np.minimum(im[own==1,0].astype(int)+0,255);im[own==1,1]=np.minimum(im[own==1,1].astype(int)+24,255);im[own==1,2]=np.minimum(im[own==1,2].astype(int)+40,255)
 pic=Image.fromarray(im);draw=ImageDraw.Draw(pic)
 for l,col in zip(loops,('#ffb53d','#23df6d')):
  pr=render.project(P[l]-origin,yaw,pitch,span,res)[0];draw.line([tuple(v[:2])for v in np.vstack([pr,pr[0]])],fill=col,width=2)
 pic.save(obs/f'actual-train-{i}.png')
 capt[str(i)]={'yawPitch':list(train[i]),'actualErodedNonGrazingPixels':int(m.sum()),'actualVisiblePatchFaces':int(visible.sum()),'actualSourceDepthSamples':len(actual),'actualExteriorTangentEligibleEdges':int((vc[:,i]>=4).sum()),'actualObservationSHA':sha(obs/f'visible-{i}.npz'),'sourceImageSHA':sha(obs/f'actual-train-{i}.png')}
ok=vc.max(1)>=4;NP=np.where(ok[:,None],norm[adj],0)
np.savez_compressed(obs/'exterior-tangents.npz',qualified=ok,exteriorNormal=NP,counts=vc)
# Fixed diagnostic physical native shoulder raise/adduction. Local X nearly world-Z, confirmed from source inverse bind rotation.
j=names.index('UpperArm_L');basis=src['bind'][j,:3,:3];basis/=np.linalg.norm(basis,axis=0);axis=basis[:,0]
# Source-backed relative axis express true native bone geometry.
rec={'scope':'Actual Akane CC0 native shoulder/axilla/upper-arm annulus. Private source target interior only evaluator. Fit receives exact two native source-assisted cuff P/W, exact bind, common train visible native depths/normals and visible exterior tangents (oracle observations, not RGB-only), no held data or hidden native interior. All context rest P/I retained; poses exclude invalid original distant finger triangles from tested domain, no source mutation or global native contact pass claim.',
 'nativeSourceSHA':sha(D/'native-akane-private.npz'),'sourceSelection':{'x_min':.085,'x_max':.209,'y_min':.970,'meshConnectedComponentSeedM':[.17,1.12,0],'actualPatchTopology':stats},'actualRigLeftUpperArmOriginM':origin.tolist(),'actualDiagnosticLocalXAxisWorld':axis.tolist(),'actualTwoRimCounts':[25,11],'actualSourcePatchFaceAreaMm2':float(areas[S].sum()/2*1e6),'actualNativeTargetAreaObservedFraction':float(areas[cover].sum()/areas[S].sum()),'actualNativeTargetFacesObserved':int(cover.sum()),'actualNativeTargetFacesTotal':int(S.sum()),'actualQualifiedExteriorTangentEdges':int(ok.sum()),'actualQualifiedByCuff':[int(ok[:25].sum()),int(ok[25:].sum())],'requiredTotalTangentEdges':26,'requiredEachCuffTangentEdges':[18,8],'actualPatchAreaQualificationPass':bool(areas[cover].sum()/areas[S].sum()>=.85),'actualRimTangentQualificationPass':bool(ok.sum()>=26 and ok[:25].sum()>=18 and ok[25:].sum()>=8),'actualInvalidOriginalWeightRows':int((~src['validWeightRows']).sum()),'actualContextInvalidFaceRowsForPoseExclusion':int((~src['validWeightRows'][F[~S]]).any(1).sum()),'trainViews':train,'heldViewsNotRendered':held,'spanM':span,'resolution':res,'capture':capt,'rimRigSHA':sha(obs/'rim-rig.npz'),'visibleExteriorTangentSHA':sha(obs/'exterior-tangents.npz'),'nativeTruthPrivateSHA':sha(ev/'true-native-patch.npz'),'nativeContextPrivateSHA':sha(ev/'true-native-context.npz'),'elapsedSeconds':time.monotonic()-T}
# Actual boundary polar monotonicity measured only on provided rim.
r=[]
for l in loops:
 X=P[l,1:]-P[l,1:].mean(0);ang=np.arctan2(X[:,1],X[:,0]);step=np.angle(np.exp(1j*(np.roll(ang,-1)-ang)));sign=np.sign(step.sum());r.append({'count':len(l),'physicalXSpreadMm':float(np.ptp(P[l,0])*1000),'negativeOrBacktrackingPolarEdges':int((sign*step<0).sum()),'angularSpanRadians':float(step.sum()),'signedPolarStepMinDeg':float(np.degrees((sign*step).min()))})
rec['actualRimPolarDiagnostic']=r
(obs/'packet.json').write_text(json.dumps(rec,indent=2)+'\n');(D/'qualification-receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
# Source-only board with full real native registration, actual cuff topology annotations.
W0=320;im=Image.new('RGB',(3*W0,2*(W0+28)+60),'white');d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',17);b=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',20)
d.text((7,7),'Actual Akane native shoulder / axilla / upperarm region',font=b,fill='#172230')
d.text((7,33),f"216T native annulus | actual 25 / 11 directed cuffs | observed {rec['actualNativeTargetAreaObservedFraction']*100:.1f}% surface area",font=font,fill='#26384b')
for i,y in enumerate(train):
 x=i%3*W0;z=60+i//3*(W0+28);im.paste(Image.open(obs/f'actual-train-{i}.png').resize((W0,W0)),(x,z));d.text((x+4,z+W0+2),f'Actual train {y[0]:+d}/{y[1]:+d}',font=font,fill='#172230')
im.save(D/'actual-annulus-qualified-board.jpg',quality=95)
print(json.dumps({k:v for k,v in rec.items()if k not in('capture','scope')},indent=2))
