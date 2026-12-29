"""Presentation-only enlargement of actual first saved native stock RGB and source-face overlay; no fit, render or strict evaluation."""
from source import *
from PIL import Image,ImageDraw,ImageFont
w=J(D/'witness.json');r=J(D/'result.json');rec=J(D/'held-render/receipt.json')
assert S(D/'actual-physique-basis-crossing.jpg')==w['actualBoardSHA256'];role=w['role'];case=w['case'];pair=w['actualOriginalFaceIDs'];_,z,*_=original(role);T=z['F'][pair]
cam=next(x['actualCamera']for x in rec['records']if x['id']==role+'-source-'+case);t=np.asarray(cam['target']);R=np.asarray(cam['right']);U=np.asarray(cam['up']);span=cam['spanM'];S0=J(D/'held-config.json')['fineResolution']
def project(p):return np.stack((S0/2+(p-t)@R*S0/span,S0/2-(p-t)@U*S0/span),axis=-1)
C={};imgs={}
for a in ('source','A','B'):
 key=f'{role}-{a}-{case}';p=D/'private-evaluation'/f'{key}.npz';assert S(p)==w['actualSameNativeGeometryWitnessHashes'][a];q=np.load(p);C[a]=project(q['worldPhysical'][T])
 f=D/'held-render'/f'{key}.npz';assert S(f)==rec['actualFrameNPZSHA256'][key];imgs[a]=Image.fromarray(np.load(f)['color'][...,:3])
s=np.concatenate([v.reshape(-1,2)for v in C.values()]);center=s.mean(0);side=46;x0,y0=np.rint(center-side/2).astype(int);x0=int(np.clip(x0,0,S0-side));y0=int(np.clip(y0,0,S0-side));x1,y1=x0+side,y0+side
F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
im=Image.new('RGB',(1440,640),(249,249,247));d=ImageDraw.Draw(im);font=lambda n,b=False:ImageFont.truetype(B if b else F,n)
d.text((24,15),f'Q9/e89 | Actual {role} HAND contact witness, stable faces {pair}',font=font(32,True),fill='#20343c');d.text((24,60),f'Same native camera, exact 46x46 actual RGB crop enlarged 9x; no new capture. X-ray projection of the same faces.',font=font(18),fill='#20343c')
for j,a in enumerate(('source','A','B')):
 x=20+j*475;y=135;ss=side*9;d.text((x+6,103),f'{a}: proper strict crossing = {w["actualPairStrictByArm"][a]}',font=font(20,True),fill='#20343c')
 zz=imgs[a].crop((x0,y0,x1,y1)).resize((ss,ss),Image.Resampling.NEAREST);dd=ImageDraw.Draw(zz)
 for i,tri in enumerate(C[a]):
  q=(tri-[x0,y0])*9;dd.line([tuple(v)for v in np.vstack((q,q[0]))],fill=('#ff5a32','#00baff')[i],width=3)
 im.paste(zz,(x+12,y))
d.text((24,575),'Same original triangle IDs shown even where not intersecting. The unmarked body color is original actual stock RGB; zoomed pixels are not new detail.',font=font(17),fill='#20343c')
p=D/'actual-physique-basis-crossing-zoom.jpg';assert not p.exists();im.save(p,quality=95,subsampling=0);dump(D/'zoom-witness-receipt.json',{'actualOriginalWitnessBoardSHA256':w['actualBoardSHA256'],'actualFrozenSameFacePair':pair,'actualOriginalRawCropXYXY':[x0,y0,x1,y1],'presentationOnlyNearestPixelZoom':9,'actualZoomBoardSHA256':S(p),'actualNoNewFitRenderOrStrict':True});print(S(p))
