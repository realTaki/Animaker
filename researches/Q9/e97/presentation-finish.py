"""Approved text-only analytic label clarification and actual existing-array seam witness. No rendering/fit/scoring."""
from source import *
from PIL import Image,ImageDraw,ImageFont
r=J(D/'result.json');F0=J(D/'fit-output/profile-fit-receipt.json');q=J(D/'qualification.json');data=np.load(D/'private-source/source.npz');F=data['physicalF'];sel=set(data['originalFaceIDs']);S0=J(D/'held-render/receipt.json');c=J(D/'held-config.json');font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if b else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
orig=D/'actual-e97-native-sections.jpg';assert S(orig)=='a959728f10bae16f4da83c44261056c2e398b6c045e3bdebc76e491e04274899'
im=Image.open(orig).convert('RGB');d=ImageDraw.Draw(im)
for i in range(9):
 x0=25+(i%3)*510;y0=105+(i//3)*420;d.rectangle((x0,y0+26,x0+490,y0+49),fill=(249,249,247));a=F0['arms']['A']['rows'][i];b=F0['arms']['B']['rows'][i];d.text((x0,y0+29),f'Analytic fit support RMS A {a["observedSupportRMSMm"]:.2f} / B {b["observedSupportRMSMm"]:.2f} mm',font=font(15),fill='#20343c')
f=D/'actual-e97-native-sections-corrected.jpg';assert not f.exists();im.save(f,quality=95,subsampling=0)
dump(D/'section-label-clarification.json',{'actualOriginalBoardSHA256':S(orig),'actualCorrectedBoardSHA256':S(f),'scope':'Only nine label rows clarified fitted analytic support residual vs actual exported native mesh curves. Exact first board and all numeric values/native images remain.'})
E=defaultdict(list)
for i,t in enumerate(F):
 for a,b in zip(t,np.roll(t,-1)):E[tuple(sorted((int(a),int(b))))].append(i)
seam=[(e,v)for e,v in sorted(E.items())if len(v)==2 and (v[0]in sel)!=(v[1]in sel)];assert len(seam)==43
case=max(r['actualSixHeldObservations'],key=lambda x:x['arms']['B']['actualSeamMaxPositiveSourceRelativeIncreaseDeg']);id=case['case']['id'];arms=['source','A','B'];N=np.array([v for e,v in seam]);aa={};angles={}
for arm in arms:
 ff=D/'private-evaluation'/f'{arm}-{id}.npz';assert S(ff)==case['arms'][arm]['actualPrivateEvidenceSHA256'];aa[arm]=np.load(ff);P=aa[arm]['worldPhysical'];T=P[F];nr=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);nr/=np.maximum(np.linalg.norm(nr,axis=1)[:,None],1e-20);angles[arm]=np.rad2deg(np.arccos(np.clip((nr[N[:,0]]*nr[N[:,1]]).sum(1),-1,1)))
i=int(np.argmax(angles['B']-angles['source']));edge,faceids=seam[i];assert abs((angles['B']-angles['source'])[i]-case['arms']['B']['actualSeamMaxPositiveSourceRelativeIncreaseDeg'])<1e-9
g=c['resolution'];ax=prior.camera_axes(case['case']['yaw'],case['case']['pitch']);t=np.asarray(c['cameraTarget']);span=c['cameraSpanM']
def proj(P):
 v=(P-t)@ax.T;return np.stack([g/2+v[:,0]*g/span,g/2-v[:,1]*g/span],axis=-1)
coords={a:proj(z['worldPhysical'][F[faceids]])for a,z in aa.items()};pp=np.concatenate([v.reshape(-1,2)for v in coords.values()]);lo=np.maximum(np.floor(pp.min(0)-28),0).astype(int);hi=np.minimum(np.ceil(pp.max(0)+28),g).astype(int);assert np.all(hi>lo)
def wire(a):
 z=aa[a];v=np.repeat(z['wire'][...,None],3,axis=-1);m=z['localOwner']==1;v[m]=(v[m].astype(float)*.72+np.array([80,190,190])*.28).astype('u1');return Image.fromarray(v)
B=Image.new('RGB',(1500,820),(249,249,247));d=ImageDraw.Draw(B)
d.text((20,12),f'Q9/e97 | Actual remaining local seam turn witness, {id}',font=font(33,True),fill='#20343c')
d.text((20,57),f'Same original physical edge {edge} and adjacent faces {faceids}; exact native source and candidate saved wire pixels, X-ray mark.',font=font(18),fill='#20343c')
for j,a in enumerate(arms):
 x=15+j*495;d.text((x+8,104),f'{a}: same-edge actual dihedral {angles[a][i]:.2f} deg',font=font(20,True),fill='#20343c')
 w=wire(a);dr=ImageDraw.Draw(w)
 for k,tr in enumerate(coords[a]):dr.line([tuple(v)for v in np.vstack([tr,tr[0]])],fill=('#fb6538','#18bdf6')[k],width=2)
 w.thumbnail((476,390));B.paste(w,(x+(485-w.width)//2,135))
 crop=wire(a).crop(tuple(np.r_[lo,hi]));scale=min(430/crop.width,245/crop.height);crop=crop.resize((round(crop.width*scale),round(crop.height*scale)),Image.Resampling.NEAREST);dr=ImageDraw.Draw(crop)
 for k,tr in enumerate(coords[a]):dr.line([tuple(v)for v in (np.vstack([tr,tr[0]])-lo)*scale],fill=('#fb6538','#18bdf6')[k],width=3)
 B.paste(crop,(x+(485-crop.width)//2,540+(245-crop.height)//2))
d.text((20,796),'Actual B excess vs source is 19.07 deg on this same native edge; source-relative gate allows 10 deg. No added source-relative proper contacts.',font=font(15),fill='#20343c')
p=D/'actual-e97-seam-witness.jpg';assert not p.exists();B.save(p,quality=95,subsampling=0)
dump(D/'seam-witness.json',{'actualCase':id,'actualOriginalPhysicalEdge':list(edge),'actualOriginalAdjacentFaces':faceids,'actualSameEdgeTurnsDeg':{a:float(v[i])for a,v in angles.items()},'actualBLocalSourceRelativeIncreaseDeg':float((angles['B']-angles['source'])[i]),'actualPrivateEvidenceHashes':{a:case['arms'][a]['actualPrivateEvidenceSHA256']for a in arms},'actualBoardSHA256':S(p),'actualNoFitRenderOrStrictRerun':True})
print(S(f),S(p))
