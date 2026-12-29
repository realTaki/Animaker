"""Presentation-only original actual stock and CPU depth/wire held frames, plus true frozen seam crease witness. No render/fit/strict rerun."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));from source import *
D=Path(__file__).resolve().parent
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');s=J(D/'held-render/receipt.json');c=J(D/'held-config.json');p,z,X,P,F,n,L,j=source();ss=np.load(D.parent/'private-source/source-lineage-and-observation.npz');V=ss['localToPhysical'];sel=ss['originalFaceIDs'];selset=set(sel.tolist());S0=c['resolution'];roles=['source','A','B'];font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if b else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
def text(d,xy,sz,n=17,b=False):d.text(xy,sz,font=font(n,b),fill='#20343c')
def stock(arm,id):
 f=D/'held-render'/f'{arm}-{id}.npz';assert S(f)==s['actualFrameNPZSHA256'][f'{arm}-{id}'];q=np.load(f);return q['color'][...,:3]
def actual(arm,id):
 f=D/'private-evaluation'/f'{arm}-{id}.npz';rr=next(x for x in r['actualSixHeldObservations']if x['case']['id']==id);assert S(f)==rr['arms'][arm]['actualPrivateEvidenceSHA256'];return np.load(f)
def paste(im,a,box):
 x,y,w,h=box;z=Image.fromarray(a,'RGB');z.thumbnail((w,h),Image.Resampling.LANCZOS);im.paste(z,(x+(w-z.width)//2,y+(h-z.height)//2))
def c3(z,mode):
 a=np.repeat(z[mode][...,None],3,axis=2);m=z['localOwner']==1;a[m]=(a[m].astype(float)*.72+np.array([80,190,190])*.28).astype('u1');return a
def save(im,name):
 p=D/name;assert not p.exists();im.save(p,quality=95,subsampling=0);print(name,S(p),flush=True)
# All six actual source/candidate stock and geometric wire crops.
C=Image.new('RGB',(1780,1720),(249,249,247));d=ImageDraw.Draw(C);text(d,(20,12),'Q9/e95 | Real native three-boundary sparse interpolation',33,True)
text(d,(20,57),'Original PC body; same actual 96 visible anchors + 84 rim points. B plate is better than A membrane, both fail absolute shape/seam gates.',19)
for j,h in enumerate(['Source actual stock','A actual stock','B actual stock','Source native wire','A native wire','B native wire']):text(d,(201+j*258,102),h,16,True)
for i,row in enumerate(r['actualSixHeldObservations']):
 id=row['case']['id'];y=140+i*250
 text(d,(13,y+10),id,17,True)
 for n,arm in enumerate(['A','B']):
  a=row['arms'][arm];text(d,(13,y+43+n*62),f'{arm} RMS {a["actualLocalPhysicalWorldErrorMm"]["RMS"]:.2f}mm',15);text(d,(13,y+63+n*62),f'seam p95 {a["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.1f} deg',15);text(d,(13,y+83+n*62),f'new proper {a["actualNewSourceRelativeStrictPairCount"]}',15)
 for j,arm in enumerate(roles):paste(C,stock(arm,id),(194+j*258,y,244,240))
 for j,arm in enumerate(roles):paste(C,c3(actual(arm,id),'wire'),(194+(j+3)*258,y,244,240))
text(d,(22,1660),'Teal = source-known native patch on first-hit wire (context gray). Actual root/upper-leg rotations are diagnostic on original rig, not captured motion.',17)
save(C,'actual-e95-all-views.jpg')
# Compact actual three-view clay/wire and source depth error, same real captured source poses.
M=Image.new('RGB',(1500,1530),(249,249,247));d=ImageDraw.Draw(M)
text(d,(20,10),'Q9/e95 | Same true source, different interpolation',33,True)
text(d,(20,57),'Physical patch and rim topology identical. Wire shows true geometry; local first-hit depth error visualized on matched visible owner.',18)
for j,h in enumerate(['Actual source','A harmonic','B biharmonic','A depth error','B depth error']):text(d,(215+j*292,100),h,16,True)
for i,id in enumerate(['REST-OBLIQUE','REST-LOW','FLEX-L']):
 y=135+i*432;rr=next(x for x in r['actualSixHeldObservations']if x['case']['id']==id)
 text(d,(18,y),id,19,True)
 aa={arm:actual(arm,id)for arm in roles}
 for j,arm in enumerate(roles):paste(M,c3(aa[arm],'clay'),(8+j*292,y+35,288,285))
 for j,arm in enumerate(['A','B']):
  x=aa['source'];z=aa[arm];cm=(x['localOwner']==1)&(z['localOwner']==1);err=np.zeros_like(x['localDepth']);err[cm]=abs(x['localDepth'][cm]-z['localDepth'][cm])*1000;rgb=np.stack([np.clip(err*13,0,255),np.clip(err*4,0,255),np.zeros_like(err)],axis=-1).astype('u1');paste(M,rgb,(8+(3+j)*292,y+35,288,285));a=rr['arms'][arm]
  text(d,(10+j*740,y+326),f'{arm}: local depth MAE {a["actualLocalVisible"]["actualCommonFirstHitDepthAbsMm"]["MAE"]:.2f} mm; same-label P RMS {a["actualLocalPhysicalWorldErrorMm"]["RMS"]:.2f} mm',17)
 text(d,(10,y+355),f'Actual local seam p95 source {rr["arms"]["source"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.1f} / A {rr["arms"]["A"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.1f} / B {rr["arms"]["B"]["actualSourceOrCandidateSeamTurnDeg"]["surplus"] if False else rr["arms"]["B"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.1f} deg; zero new proper contacts.',16)
 d.line((20,y+394,1480,y+394),fill='#b3c2c8',width=2)
text(d,(20,1450),'Depth error black = zero / not a common visible patch pixel; red/orange via 13/4 brightness per mm. B still above absolute native shape/depth/seam gates.',16)
save(M,'actual-e95-compact-depth.jpg')
# Exact measured worst B seam edge, read-only frozen geometry.
edges=defaultdict(list)
for k,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):edges[tuple(sorted((int(a),int(b))))].append(k)
seam=[(e,v)for e,v in sorted(edges.items())if len(v)==2 and (v[0]in selset)!=(v[1]in selset)]
assert len(seam)==84
row=max(r['actualSixHeldObservations'],key=lambda x:x['arms']['B']['actualSourceOrCandidateSeamTurnDeg']['max']);id=row['case']['id'];aa={a:actual(a,id)for a in roles}
def ang(P):
 T=P[F];n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);l=np.linalg.norm(n,axis=1);n=n/np.maximum(l[:,None],1e-20);E=np.array([v for e,v in seam]);return np.rad2deg(np.arccos(np.clip((n[E[:,0]]*n[E[:,1]]).sum(1),-1,1)))
angs={a:ang(x['worldPhysical'])for a,x in aa.items()};j0=int(np.argmax(angs['B']));e,faces=seam[j0];assert abs(angs['B'][j0]-row['arms']['B']['actualSourceOrCandidateSeamTurnDeg']['max'])<1e-9
case=row['case'];ax=camera_axes(case['yaw'],case['pitch']);target=np.array(c['cameraTarget']);span=c['cameraSpanM']
def project(P):
 q=(P-target)@ax.T;return np.stack([S0/2+q[:,0]*S0/span,S0/2-q[:,1]*S0/span],axis=-1)
Q={a:project(x['worldPhysical'][F[faces]])for a,x in aa.items()};ss0=np.concatenate([v.reshape(-1,2)for v in Q.values()]);lo=np.maximum(np.floor(ss0.min(0)-24),0).astype(int);hi=np.minimum(np.ceil(ss0.max(0)+24),S0).astype(int);assert np.all(hi>lo)
C0=Image.new('RGB',(1500,830),(249,249,247));d=ImageDraw.Draw(C0);text(d,(20,10),f'Q9/e95 | Actual maximum B seam crease witness: {id}',33,True)
text(d,(20,55),f'Original physical boundary edge {e}; same original face IDs {faces}. Source and both held candidates on actual same camera.',18)
for j,a in enumerate(roles):
 x=12+j*495;text(d,(x+10,105),f'{a}: actual same-edge turn {angs[a][j0]:.2f} deg',20,True)
 w=Image.fromarray(c3(aa[a],'wire'));dr=ImageDraw.Draw(w)
 for k,tri in enumerate(Q[a]):dr.line([tuple(v)for v in np.vstack([tri,tri[0]])],fill=('#fb6232','#00a9ff')[k],width=2)
 paste(C0,np.asarray(w),(x,139,485,405));crop=Image.fromarray(c3(aa[a],'wire')).crop(tuple(np.r_[lo,hi]));ratio=min(420/crop.width,245/crop.height);ww,hh=round(crop.width*ratio),round(crop.height*ratio);crop=crop.resize((ww,hh),Image.Resampling.NEAREST);dr=ImageDraw.Draw(crop)
 for k,tri in enumerate(Q[a]):dr.line([tuple(v)for v in (np.vstack([tri,tri[0]])-lo)*ratio],fill=('#fb6232','#00a9ff')[k],width=3)
 C0.paste(crop,(x+(485-ww)//2,557+(245-hh)//2))
text(d,(21,810),'Actual geometric dihedral; selected same source edge may be occluded. Enlarged crop is existing wire pixels, not a new render.',15)
save(C0,'actual-e95-seam-witness.jpg')
dump(D/'seam-witness.json',{'actualCase':id,'actualOriginalPhysicalEdge':list(e),'actualOriginalAdjacentPhysicalFaces':faces,'actualSameEdgeTurnsDeg':{a:float(v[j0])for a,v in angs.items()},'actualBoardSHA256':S(D/'actual-e95-seam-witness.jpg'),'actualNoNewFitRenderStrict':True})
