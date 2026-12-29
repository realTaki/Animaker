"""Actual saved native stock and direct saved world section comparison; presentation only, no render or scoring."""
from source import *
from PIL import Image,ImageDraw,ImageFont
R0=J(D/'result.json');S0=J(D/'held-render/receipt.json');fit=J(D/'fit-output/profile-fit-receipt.json');C=J(D/'held-config.json')
sourcez=np.load(D/'private-source/source.npz');F=sourcez['physicalF'];q=J(D/'qualification.json')
font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if b else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
def text(d,xy,t,n=17,b=False):d.text(xy,t,font=font(n,b),fill='#20343c')
def actual(arm,id):
 f=D/'private-evaluation'/f'{arm}-{id}.npz';row=next(x for x in R0['actualSixHeldObservations']if x['case']['id']==id);assert S(f)==row['arms'][arm]['actualPrivateEvidenceSHA256'];return np.load(f)
def stock(arm,id):
 f=D/'held-render'/f'{arm}-{id}.npz';assert S(f)==S0['actualFrameNPZSHA256'][f'{arm}-{id}'];return np.load(f)['color'][...,:3]
def tint(x,mode):
 v=np.repeat(x[mode][...,None],3,axis=2);m=x['localOwner']==1;v[m]=(v[m].astype(float)*.72+np.array([80,190,190])*.28).astype('u1');return v
def paste(im,x,box):
 a,b,w,h=box;v=Image.fromarray(x,'RGB');v.thumbnail((w,h),Image.Resampling.LANCZOS);im.paste(v,(a+(w-v.width)//2,b+(h-v.height)//2))
def save(im,n):
 p=D/n;assert not p.exists();im.save(p,quality=95,subsampling=0);print(n,S(p),flush=True)
arms=['source','A','B']
im=Image.new('RGB',(1780,1715),(249,249,247));d=ImageDraw.Draw(im);text(d,(20,12),'Q9/e97 | Actual native calf/shin measured profile',34,True)
text(d,(20,57),'Same true source 213T, 43 exact rim points, visible y/angle chart and 8 observed supports per station; different cross-section family.',19)
for j,h in enumerate(['Actual source stock','A existing leg stock','B nonellipse stock','Actual source wire','A actual wire','B actual wire']):text(d,(192+j*259,102),h,15,True)
for i,row in enumerate(R0['actualSixHeldObservations']):
 id=row['case']['id'];y=139+i*250;text(d,(15,y+7),id,16,True)
 for j,arm in enumerate(['A','B']):
  x=row['arms'][arm];text(d,(15,y+42+j*61),f'{arm} RMS {x["actualLocalPhysicalWorldErrorMm"]["RMS"]:.2f}mm',14);text(d,(15,y+61+j*61),f'seam p95 {x["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.1f} deg',14);text(d,(15,y+80+j*61),f'new proper {x["actualNewSourceRelativeStrictPairCount"]}',14)
 for j,a in enumerate(arms):paste(im,stock(a,id),(190+j*259,y,247,240));paste(im,tint(actual(a,id),'wire'),(190+(j+3)*259,y,247,240))
text(d,(20,1665),'Teal = actual native source-known patch owner on first-hit full-body wire. Joint angles are diagnostic on original native rig, not captured motion.',16)
save(im,'actual-e97-all-held.jpg')
# Actual direct native section polygon curves at same measured y, on actual already captured source/arms world geometry.
ys=sourcez['sectionY'];curves={a:sections(actual(a,'REST-FRONT-OBLIQUE')['worldPhysical'],F,ys)for a in arms}
source_polys=np.load(D/'private-source/actualSectionPolygons.npz');assert S(D/'private-source/actualSectionPolygons.npz')==q['actualPrivateNativeSectionPolygonsSHA256']
P=Image.new('RGB',(1560,1390),(249,249,247));d=ImageDraw.Draw(P)
text(d,(22,12),'Q9/e97 | Actual exported native calf cross-sections',34,True);text(d,(22,56),'Same true source plane y; dark source, orange A, blue B. Actual final native mesh-plane intersections, including fixed-rim correction.',18)
colors={'source':'#29343b','A':'#df7439','B':'#2186b0'}
records=[]
for i,y in enumerate(ys):
 x0=25+(i%3)*510;y0=105+(i//3)*420
 pp={a:curves[a][i][0]for a in arms};closed={a:curves[a][i][1]['closed']for a in arms}
 src=source_polys[f'section{i}'];assert np.max(abs(src-pp['source']))<1e-8
 allp=np.concatenate([x for x in pp.values()if x is not None]);lo=allp.min(0);hi=allp.max(0);mid=(lo+hi)/2;scale=300/(max(hi-lo)+.006)
 text(d,(x0,y0),f'y = {y*1000:.1f} mm',20,True)
 a=fit['arms']['A']['rows'][i];b=fit['arms']['B']['rows'][i];text(d,(x0,y0+29),f'Actual measured support RMS A {a["observedSupportRMSMm"]:.2f} / B {b["observedSupportRMSMm"]:.2f} mm',15)
 for arm,v in pp.items():
  if v is None:continue
  xy=(v-mid)*scale;xy[:,1]*=-1;xy+=[x0+250,y0+218]
  if closed[arm]:xy=np.vstack([xy,xy[0]])
  d.line([tuple(e)for e in xy],fill=colors[arm],width=4)
 # Axis and fixed physical scale display.
 xx=x0+15;yy0=y0+390;d.line((xx,yy0,xx+scale*.01,yy0),fill='#70858d',width=3);text(d,(xx,yy0-20),'10 mm',13)
 text(d,(x0+130,y0+365),f'actual closed loops: {"/".join(str(int(closed[a]))for a in arms)}',14)
 records.append({'yM':float(y),'actualSourceAndCandidateNativeSliceClosed':closed})
text(d,(25,1360),'Actual exported native cross sections, not analytic fitted curves. Intersections with original retained context are included at the true y stations.',16)
save(P,'actual-e97-native-sections.jpg')
# Compact held oblique and knee, physical source local geometry.
B=Image.new('RGB',(1470,1110),(249,249,247));d=ImageDraw.Draw(B);text(d,(20,12),'Q9/e97 | Real native source and same-camera candidate shape',32,True)
text(d,(20,58),'Original source, A existing asymmetric sampler, B bounded asymmetric nonellipse; local depth error only from common visible true patch.',17)
for j,h in enumerate(['Actual source','A leg field','B nonellipse','A actual depth error','B actual depth error']):text(d,(126+287*j,104),h,15,True)
for i,id in enumerate(['REST-FRONT-OBLIQUE','KNEE-L60']):
 y=135+i*453;row=next(x for x in R0['actualSixHeldObservations']if x['case']['id']==id);text(d,(12,y),id,20,True);aa={a:actual(a,id)for a in arms}
 for j,a in enumerate(arms):paste(B,tint(aa[a],'clay'),(5+j*292,y+36,286,300))
 for j,arm in enumerate(('A','B')):
  u=aa['source'];v=aa[arm];m=(u['localOwner']==1)&(v['localOwner']==1);e=np.zeros_like(u['localDepth']);e[m]=abs(u['localDepth'][m]-v['localDepth'][m])*1000;rgb=np.stack([np.clip(e*25,0,255),np.clip(e*8,0,255),np.zeros_like(e)],axis=-1).astype('u1');paste(B,rgb,(5+(j+3)*292,y+36,286,300))
  x=row['arms'][arm];text(d,(15+j*725,y+360),f'{arm} true local RMS {x["actualLocalPhysicalWorldErrorMm"]["RMS"]:.3f} mm; local depth MAE {x["actualLocalVisible"]["actualCommonFirstHitDepthAbsMm"]["MAE"]:.3f} mm',17)
 text(d,(14,y+395),f'Actual seam p95 source {row["arms"]["source"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.2f} / A {row["arms"]["A"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.2f} / B {row["arms"]["B"]["actualSourceOrCandidateSeamTurnDeg"]["P95"]:.2f} deg',16)
text(d,(14,1062),'Black depth error = zero or outside common true patch; error colors use 25/8 brightness per millimetre. Source native motion diagnostic only.',16)
save(B,'actual-e97-compact-depth.jpg');dump(D/'sections-presentation-receipt.json',{'scope':'Actual already-frozen native source/candidate plane intersection display only, no fit/held score/render rerun.','actualSectionClosureRows':records,'actualSectionBoardSHA256':S(D/'actual-e97-native-sections.jpg'),'actualObservedSourceShapeReferenceSHA256':q['actualPrivateNativeSectionPolygonsSHA256']})
