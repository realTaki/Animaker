"""Presentation-only exact actual stock captures and source-relative same-face witness."""
from source import *
from PIL import Image,ImageDraw,ImageFont
F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf';font=lambda n,b=False:ImageFont.truetype(B if b else F,n)
r=J(D/'result.json');rec=J(D/'held-render/receipt.json');S0=J(D/'held-config.json')['fineResolution'];R0=D/'held-render';P0=D/'private-evaluation'
for k,h in rec['actualFrameNPZSHA256'].items():assert S(R0/f'{k}.npz')==h
def im(role,arm,c,mode='color'):return np.load(R0/f'{role}-{arm}-{c}.npz')[mode][...,:3]
def paste(base,a,xywh):
 x,y,w,h=xywh;z=Image.fromarray(np.asarray(a,dtype='u1'),'RGB');z.thumbnail((w,h),Image.Resampling.LANCZOS);base.paste(z,(x+(w-z.width)//2,y+(h-z.height)//2))
def text(d,xy,s,n=16,b=False):d.text(xy,s,font=font(n,b),fill='#20343c')
def save(img,name):
 p=D/name;assert not p.exists();img.save(p,quality=95,subsampling=0);print(name,S(p),flush=True)
def diff(A,B):
 x=np.clip(np.max(abs(A.astype(float)-B.astype(float)),axis=-1)*6,0,255).astype('u1');return np.stack([x,np.minimum(x,130),np.zeros_like(x)],axis=-1)
# All fixed actual native held camera/pose cases.
canvas=Image.new('RGB',(1500,2650),(249,249,247));d=ImageDraw.Draw(canvas)
text(d,(22,10),'Q9/e89 | Actual rank10 native physique basis',34,True);text(d,(22,53),'Source known author functions; A ordinary SVD; B weighted relative-control SVD. Neutral source geometry and 58 nonselected controls remain exact.',18)
text(d,(22,84),'Actual held native source colors and actual absolute RGB difference (6x display), same fixed pose and camera.',17)
for j,h in enumerate(('Actual source','A - rank10','B - rank10','A RGB difference x6','B RGB difference x6')):text(d,(202+j*250,115),h,15,True)
for i,(role,row)in enumerate((role,x)for role in cfg()['roles'] for x in r['roles'][role]['actualHeldCases']):
 y=143+i*176;case=row['case']['id'];imgs=[im(role,arm,case)for arm in ('source','A','B')]
 if i%7==0:d.line((18,y-5,1482,y-5),fill='#a0b1b7',width=2)
 text(d,(15,y+6),f'{role} {case}',17,True)
 for j,arm in enumerate(('A','B')):
  a=row['arms'][arm];text(d,(15,y+38+j*43),f'{arm} RMS {a["actualRawWorldErrorMm"]["RMS"]:.2f}mm',14);text(d,(15,y+57+j*43),f'new {a["actualNewSourceRelativeStrictPairCount"]} pairs',14)
 for j,z in enumerate(imgs+[diff(imgs[0],imgs[1]),diff(imgs[0],imgs[2])]):paste(canvas,z,(190+j*250,y,235,170))
text(d,(22,2620),'Real sampled original rig diagnostics, not captured human motion. Black difference = identical. Source inherited strict contacts remain separate.',15)
save(canvas,'actual-physique-basis-all.jpg')
# Actual numerical known source control comparison, not unseen controls.
keys=cfg()['controlNames'];W=1680;H=1260;ch=Image.new('RGB',(W,H),(249,249,247));g=ImageDraw.Draw(ch)
text(g,(20,10),'Known actual author control endpoint error (active physical rows)',33,True)
text(g,(20,57),'40 named source controls per density; bars show actual RMS error / original active displacement RMS (percent). A blue, B orange.',18)
for j,role in enumerate(cfg()['roles']):
 e=r['roles'][role]['knownSourceAll40EndpointRows'];maxv=max(1,max(x['activeRelativePhysicalPRMS']for ar in ('A','B')for x in e[ar]));x0=22+j*840
 text(g,(x0,97),f'{role}: max displayed {maxv*100:.1f}%',22,True)
 for i,n in enumerate(keys):
  y=135+i*27;text(g,(x0,y),n,15);vals=[e[arm][i]['activeRelativePhysicalPRMS']for arm in ('A','B')]
  assert all(e[arm][i]['actualSourceControl']==n for arm in ('A','B'))
  for k,v in enumerate(vals):
   g.rectangle((x0+159,y+1+10*k,x0+159+(v/maxv)*560,y+8+10*k),fill=('#327ca1','#e7803a')[k])
  text(g,(x0+727,y),f'{vals[0]*100:.1f}/{vals[1]*100:.1f}',13)
text(g,(22,H-30),'All 40 controls were known during basis creation. Per-control shape error is reconstruction error, not an unseen-key test.',17)
save(ch,'actual-physique-basis-controls.jpg')
# Descriptive actual worst-pair witness; no additional strict call or geometry/render.
witnesses=[(row['arms'][arm]['actualNewSourceRelativeStrictPairCount'],role,row['case']['id'],arm,row)for role in cfg()['roles']for row in r['roles'][role]['actualHeldCases']for arm in ('A','B')]
m,role,case,arm,row=max(witnesses,key=lambda x:x[0])
if m:
 pair=row['arms'][arm]['actualFirstNewOriginalFacePairs'][0];src,z,*_=original(role);F0=z['F'];T=F0[pair]
 poses={a:np.load(P0/f'{role}-{a}-{case}.npz')for a in ('source','A','B')}
 assert all(S(P0/f'{role}-{a}-{case}.npz')==row['arms'][a]['actualNativePosePrivateEvidenceSHA256']for a in poses)
 def contains(a):return bool(np.any(np.all(poses[a]['strictPairs']==pair,axis=1)))
 assert not contains('source') and contains(arm)
 cam=next(x['actualCamera']for x in rec['records']if x['id']==f'{role}-source-{case}');target=np.asarray(cam['target']);R=np.asarray(cam['right']);U=np.asarray(cam['up']);span=cam['spanM']
 def project(p):return np.stack((S0/2+(p-target)@R*S0/span,S0/2-(p-target)@U*S0/span),axis=-1)
 coords={a:project(z0['worldPhysical'][T])for a,z0 in poses.items()};ss=np.concatenate([v.reshape(-1,2)for v in coords.values()]);x0,y0=np.maximum(np.floor(ss.min(0)-24),0).astype(int);x1,y1=np.minimum(np.ceil(ss.max(0)+24),S0).astype(int);assert x1>x0 and y1>y0
 C=Image.new('RGB',(1560,880),(249,249,247));d=ImageDraw.Draw(C)
 text(d,(20,10),f'Q9/e89 | Actual source-relative novel face-pair witness: {role} {case}',33,True)
 text(d,(20,60),f'Worst-count candidate {arm}: {m} new original physical face pairs; marked actual same face IDs {pair}. X-ray marking may be occluded.',18)
 for j,a in enumerate(('source','A','B')):
  x=15+515*j;text(d,(x+10,100),f'{a}: pair strict {contains(a)}, total strict {row["arms"][a]["actualStrictOriginalFacePairCount"]}',20,True)
  img=Image.fromarray(im(role,a,case),'RGB');dr=ImageDraw.Draw(img)
  for i,t in enumerate(coords[a]):
   dr.line([tuple(v)for v in np.vstack((t,t[0]))],fill=('#ff5a32','#00baff')[i],width=2)
  paste(C,np.asarray(img),(x,133,505,380));crop=img.crop((x0,y0,x1,y1));paste(C,np.asarray(crop),(x+35,540,430,295))
 text(d,(20,850),'Original stable physical source-face identities; same faces marked even when not crossing. Pair is derived from saved native true geometry, no new fit/collision.',15)
 save(C,'actual-physique-basis-crossing.jpg')
 dump(D/'witness.json',{'role':role,'case':case,'worstCountArm':arm,'actualNewCount':m,'actualOriginalFaceIDs':pair,'actualPairStrictByArm':{a:contains(a)for a in poses},'actualSameNativeGeometryWitnessHashes':{a:row['arms'][a]['actualNativePosePrivateEvidenceSHA256']for a in poses},'actualBoardSHA256':S(D/'actual-physique-basis-crossing.jpg')})
