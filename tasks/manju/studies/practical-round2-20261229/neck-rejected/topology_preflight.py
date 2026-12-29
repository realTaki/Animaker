"""One deterministic graph-edge cut qualification after raw geometric cut sliver/nonmonotone ring observation.
Actual old native topology; no candidate mesh exported. Preserve original ring vertices/attrs.
"""
from pathlib import Path
import sys,json,hashlib,time
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'));sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB,join
from strict_crossing_gate import cross_exact
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();src=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_CUFF_WORK}/candidate.glb'));m=PosedGLB(src);z=np.load(D/'cut-private.npz');pf=json.loads((D/'preflight.json').read_text());assert sha(D/'cut-private.npz')==pf['privatePreflightSHA256'];P,F,ii,idx=z['p'],z['f'],z['ii'],z['idx'];axis=z['axis'];origin=z['origin'];cut=float(z['cutStation']);radius=float(z['radial']);bodyCap=z['bodyCap'];bodyRing=z['bodyRing'];roster={n:(a,j,pr)for a,j,n,pr in m.surfaces()};parts={p.name:p for p in m.parts()};H=roster['head/0'][2];B=roster['skin.shared-body-field/0'][2];rawH=m.array(H['attributes']['POSITION']);rawB=m.array(B['attributes']['POSITION']);I=m.array(H['indices']).reshape(-1,3);J=m.array(B['indices']).reshape(-1,3);assert np.array_equal(ii[I],F);P0=rawB[bodyRing]
# Actual old body plane +1mm graph-boundary clearance under measured axial tilt: radial guard max possible y loss. This is a deterministic qualification correction, not score fitting.
cut2=max(cut,float((P0[:,1].max()+.001-origin[1]+radius*np.sqrt(1-axis[1]**2))/axis[1]));ax=(P-origin)@axis;rad=np.linalg.norm((P-origin)-ax[:,None]*axis,axis=1);g=np.maximum(ax-cut2,rad-radius);neg=g<0
E=defaultdict(list)
for f,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(f)
edges=np.array(list(E));e=edges[neg[edges].all(1)];G=coo_matrix((np.ones(len(e)*2),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(len(P),len(P)));_,labels=connected_components(G,directed=False);seed=np.argmin(P[:,1]);select=neg&(labels==labels[seed]);assert select[seed]
# Remove native faces incident to selected local negative vertices. No cut/duplicate slivers, original surviving triangles exactly unchanged.
remove=np.flatnonzero(select[F].any(1));keep=np.flatnonzero(~select[F].any(1));newF=F[keep];newI=I[keep];

def loops(F):
 E=defaultdict(list)
 for t in F:
  for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 assert all(len(v)<=2 for v in E.values())and not any(len(v)==2 and v[0]==v[1]for v in E.values());bd=[v[0]for k,v in E.items()if len(v)==1];nxt={a:b for a,b in bd};assert len(nxt)==len(bd) and set(nxt)==set(nxt.values());out=[];left=set(nxt)
 while left:
  a=min(left);q=[a];b=nxt[a]
  while b!=a:q.append(b);b=nxt[b];assert len(q)<=len(left)
  left-=set(q);out.append(np.array(q))
 return out
old=loops(F);new=loops(newF);oldkeys={frozenset(q)for q in old};nw=[q for q in new if frozenset(q)not in oldkeys];assert len(old)==3and len(new)==4and len(nw)==1;assert all(any(np.array_equal(a,b)for b in new)for a in old) # same start/direction
ring=nw[0];assert len(ring)>10;HQ=P[ring];
assert HQ[:,1].min()>P0[:,1].max()+.0005,('actual rim below body clearance',HQ[:,1].min());oldbody=cross_exact(P,F,rawB,J);newbody=cross_exact(P,newF,rawB,np.delete(J,bodyCap,axis=0));assert len(oldbody)==231 and len(newbody)==0;assert set(oldbody[:,0])<=set(remove)
# Exact original anterior jaw protected; all retained raw face indices not altered. Boundary actual effective coordinate/weight identity.
chin=np.flatnonzero((P[:,2]>.060)&(P[:,1]<1.38));assert not set(chin)&set(F[remove].ravel()),'one-ring would remove anterior jaw'
# Raw render duplicate physical vertices might have separate UV but must have equal actual skin weights. Choose a representative from actual retained faces for bridge.
W=m.array(H['attributes']['WEIGHTS_0']);K=m.array(H['attributes']['JOINTS_0']);rs=[];dups=[];withinMax=0.
for i in ring:
 raw=np.unique(newI[ii[newI]==i]);assert len(raw)>0;rep=int(raw.min());rs.append(rep);oldweights=np.zeros((len(raw),len(m.doc['skins'][0]['joints'])))
 for j,t in enumerate(raw):np.add.at(oldweights[j],K[t].astype(int),W[t]);
 withinMax=max(withinMax,float(np.max(abs(oldweights-oldweights[0]))));dups.append(len(raw))
assert withinMax<1e-7
assert np.array_equal(P[ring],rawH[rs]);assert np.array_equal(rawB[bodyRing],P0)
# Source old geometry actual local cut ring reasoning/visibility picture. Original head face ownership; removed above rim faces highlighted on actual native clay.
acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')));frames=[0,45,70,90,138];yaws=[float(acq['yaw'][i])for i in frames];WT,HT=310,370;span=.22;target=[0,1.375,0];font=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf',16);bold=ImageFont.truetype('/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf',21);im=Image.new('RGB',(5*WT,2*(HT+26)+50),'white');draw=ImageDraw.Draw(im);draw.text((8,8),'Actual local neck cut qualification | red removed old faces, blue retained native head rim, green exact body rim',font=bold,fill='#18202b')
pp=[p for p in parts.values()if p.name=='head/0'or p.name=='skin.shared-body-field/0'];pts,t,o=join(pp);headStart=0 if pp[0].name=='head/0' else len(pp[0].triangles);faceIDs=headStart+remove
for k,yaw in enumerate(yaws):
 c=Camera(target,span,yaw,0,(HT,WT));p2=c(pts);h,b,depth=raster(p2,t,(HT,WT),np.array([not v.two_sided for v in pp])[o]);a=clay(pts,t,h,c);mask=np.isin(h,faceIDs);highlight=a.copy();highlight[mask]=(.35*a[mask]+.65*np.array([239,61,73])).astype('uint8');tile=Image.fromarray(highlight);dd=ImageDraw.Draw(tile)
 for q,col in [(HQ,'#1b84d1'),(P0,'#239f55')]:
  xy=c(q)[:,:2];dd.line([tuple(v)for v in np.r_[xy,xy[:1]]],fill=col,width=3)
 yy=50;im.paste(tile,(k*WT,yy));draw.text((k*WT+3,yy+HT+4),f'Old real overlap ~{yaw:+.1f}',font=font,fill='#18202b')
 # Pure retained actual source topology (open gap shown, not candidate bridge).
 t2=np.delete(t,faceIDs,axis=0);# also remove actual 8 body cap triangles from concatenated indices by original offset and remap
 keep0=np.ones(len(t),bool);keep0[faceIDs]=False;bodyStart=0 if pp[0].name=='skin.shared-body-field/0' else len(pp[0].triangles);keep0[bodyStart+bodyCap]=False
 h2,_,_=raster(p2,t[keep0],(HT,WT),np.array([not v.two_sided for v in pp])[o][keep0]);a2=clay(pts,t[keep0],h2,c);tile=Image.fromarray(a2);dd=ImageDraw.Draw(tile)
 for q,col in[(HQ,'#1b84d1'),(P0,'#239f55')]:xy=c(q)[:,:2];dd.line([tuple(v)for v in np.r_[xy,xy[:1]]],fill=col,width=3)
 y2=50+HT+26;im.paste(tile,(k*WT,y2));draw.text((k*WT+3,y2+HT+4),'Actual native cut support (no bridge)',font=font,fill='#18202b')
im.save(D/'actual-neck-support-preflight.jpg',quality=94)
rec={'originalNativeSHA256':sha(src),'initialDiagnosticSHA256':sha(D/'preflight.json'),'deterministicCutStationOldM':cut,'deterministicCutStationNewM':cut2,'actualAxialGuardBoundFromBodyTopAndRadialTilt':True,'actualNativeRemovedHeadFaces':len(remove),'actualNativeRetainedHeadFaces':len(keep),'actualNewOrderedHeadRimCount':len(ring),'actualNewOrderedHeadRimBoundsM':[HQ.min(0).tolist(),HQ.max(0).tolist()],'actualHeadRimAboveBodyMinMM':float((HQ[:,1].min()-P0[:,1].max())*1000),'actualAllOldHeadFaceRimLoopSizes':[len(v)for v in old],'actualRetainedNewRingSizes':[len(v)for v in new],'actualOldEyeAndMouthRimsExactOrder':True,'actualAnteriorChinVerticesUnchanged':len(chin),'actualOriginalBodyCapT':len(bodyCap),'actualOriginalBodyRimV':len(bodyRing),'actualPriorHeadBodyCrosses':len(oldbody),'actualRetainedOpenHeadBodyCrosses':len(newbody),'actualOldCrossFacesAllRemoved':True,'actualRingNativeDuplicateRowsMax':max(dups),'actualHeadRimWeightDuplicateEffectiveMaxDiff':withinMax,'actualRimEdgeLengthMmMinMedianMax':(np.percentile(np.linalg.norm(np.roll(HQ,-1,axis=0)-HQ,axis=1),[0,50,100])*1000).tolist(),'actualHeadRingNativeVertexIDs':ring.tolist(),'actualHeadRingRetainedRawRepresentativeIDs':rs,'actualBodyRingNativeRawIDs':bodyRing.tolist(),'actualBoardSHA256':sha(D/'actual-neck-support-preflight.jpg'),'elapsedSeconds':time.monotonic()-T,'scope':'Read-only local actual native graph cut, no split sliver triangles, exact old retained P/I, original 36+36+24 apertures and anterior jaw protected. Open cut not candidate bridge. No held score used; actual physical local feasibility only.'}
np.savez_compressed(D/'topology-preflight-private.npz',P=P,F=F,ii=ii,idx=idx,remove=remove,keep=keep,headRing=ring,headRawRing=np.array(rs),bodyCap=bodyCap,bodyRing=bodyRing,axis=axis,origin=origin,cutStation=cut2);rec['privateSHA256']=sha(D/'topology-preflight-private.npz');(D/'topology-preflight.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps({k:v for k,v in rec.items()if k not in('actualHeadRingNativeVertexIDs','actualHeadRingRetainedRawRepresentativeIDs')},indent=2))
