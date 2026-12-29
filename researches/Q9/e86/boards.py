"""Descriptive post-result actual stock frames/crops only; changes scaled for legibility; no scoring."""
from source import *
from PIL import Image,ImageDraw,ImageFont
F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';B='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
font=lambda n,b=False:ImageFont.truetype(B if b else F,n)
r=J(D/'result.json');a=J(D/'candidate-receipt.json');q=J(D/'raw-qualification.json');rr=J(D/'held-render/receipt.json');HDS=D/'held-render'
for x,v in rr['actualFrameNPZSHA256'].items():assert S(HDS/f'{x}.npz')==v
for h in ['candidate-freeze.sha256','prereg.sha256']:
 for l in (D/h).read_text().splitlines():
  s,f=l.split(maxsplit=1);assert S(D/f)==s
def actual(role,arm,ca):return np.load(HDS/f'{role}-{arm}-{ca}.npz')
def pasted(base,arr,box):
 x,y,w,h=box;im=Image.fromarray(arr[...,:3]if arr.shape[-1]==4 else arr,'RGB');im.thumbnail((w,h),Image.Resampling.LANCZOS);base.paste(im,(x+(w-im.width)//2,y+(h-im.height)//2))
def diff(A,B,mode):
 d=np.max(abs(A[mode][...,:3].astype(float)-B[mode][...,:3].astype(float)),axis=2)
 k=np.clip(d*12,0,255).astype('u1');return np.stack([k,np.minimum(k,110),np.zeros_like(k)],axis=-1)
def roleids(o):return o[...,0].astype(int)+256*o[...,1].astype(int)+65536*o[...,2].astype(int)
def top(x,field):
 return max((z.get(field,-1)or 0)for z in x['actualActiveColorOwners']if z['qualifiedVisibleOwnerCase'])
def save(im,name):
 p=D/name;assert not p.exists();im.save(p,quality=95,subsampling=0);print(name,S(p))
c=J(D/'held-config.json')
allcases=c['cases']
canvas=Image.new('RGB',(1600,2180),(249,249,247));d=ImageDraw.Draw(canvas)
d.text((25,15),'Q9/e86 | Actual native texture UV precision',font=font(34,True),fill='#16252c');d.text((25,62),'Original F32 / U16 normalized / U8 normalized; identical 3D geometry. All 12 locked held native color views.',font=font(19),fill='#263941')
for i,h in enumerate(['Source F32','U16 (4B/vertex)','U8 (4B/vertex padded)','U16 error x12','U8 error x12']):
 d.text((292+260*i,100),h,anchor='ma',font=font(17,True),fill='#192b33')
for i,ca in enumerate(allcases):
 role,cd=ca['role'],ca['id'];y=142+i*168
 if i%4==0:d.line((20,y-7,1580,y-7),fill='#a0b1b7',width=2)
 vals={arm:actual(role,arm,cd)for arm in ('F32','U16','U8')};f0=vals['F32']
 d.text((20,y+8),f'{role} {cd}',font=font(19,True),fill='#192b33');d.text((20,y+36),f'{ca["yaw"]:+d} / {ca["pitch"]:+d} deg',font=font(15),fill='#405761')
 for j,arm in enumerate(('U16','U8')):
  x=next(x for x in r['tiers'][arm]['actualFixedHeldCases']if x['case']['id']==cd)
  d.text((20,y+63+j*23),f'{arm} MAE max {top(x,"actualRGBMAE255"):.3f}',font=font(15),fill='#405761')
 for j,z in enumerate([vals['F32']['color'],vals['U16']['color'],vals['U8']['color'],diff(f0,vals['U16'],'color'),diff(f0,vals['U8'],'color')]):pasted(canvas,z,(160+j*260,y,260,161))
d.text((20,2160),'Error color is displayed with 12x max-channel amplification (black = identical); no geometry change or art judgement.',font=font(13),fill='#405761')
save(canvas,'actual-active-uv-all.jpg')
# Fixed highest actual U8 visible deviation case per role, and maximum pixel region for descriptive detail only.
board=Image.new('RGB',(1600,1440),(249,249,247));d=ImageDraw.Draw(board)
d.text((25,14),'Q9/e86 | Native active UV: actual comparison',font=font(34,True),fill='#182b34')
d.text((25,60),'Each role: largest observed U8 owner RGB MAE or normal-angle RMS; full native geometry and source textures unchanged.',font=font(16),fill='#405761')
for j,h in enumerate(('Actual source F32','Actual U16','Actual U8','U8 error x12')):
 d.text((230+j*390,100),h,anchor='ma',font=font(18,True),fill='#182b34')
for row,role in enumerate(SOURCE):
 y=145+row*415;mode='color'if role=='Pilot'else'mapped'
 rows=[x for x in r['tiers']['U8']['actualFixedHeldCases']if x['role']==role];field='actualRGBMAE255'if role=='Pilot'else'actualMappedNormalRMSDeg';case=max(rows,key=lambda x:top(x,field));cd=case['case']['id'];A=actual(role,'F32',cd);B0=actual(role,'U16',cd);C=actual(role,'U8',cd)
 x16=next(x for x in r['tiers']['U16']['actualFixedHeldCases']if x['case']['id']==cd);fulls=[A[mode],B0[mode],C[mode],diff(A,C,mode)]
 # Crop body/face actual owner bounding box for readable source, no invented image.
 owner=roleids(A['owner']);ids={z['nodeID']+1 for z in q['roles'][role]['actualActiveTextureUVRows']};mask=np.isin(owner,list(ids));yy,xx=np.nonzero(mask);h,w=mask.shape
 x0=max(0,int(xx.min())-8);x1=min(w,int(xx.max())+9);y0=max(0,int(yy.min())-8);y1=min(h,int(yy.max())+9)
 # Use same visual crop in all arms.
 for j,z in enumerate(fulls):pasted(board,z[y0:y1,x0:x1],(40+j*390,y+33,380,328))
 units='RGB levels'if role=='Pilot'else'deg RMS, mapped normals'
 v16=a['roles'][role]['U16'];v8=a['roles'][role]['U8'];pct=100*v16['actualWholeFileBytesSaved']/v16['actualSourceBytes']
 d.text((30,y-2),f'{role} | {cd} | {units} U16 {top(x16,field):.4f} / U8 {top(case,field):.4f} | whole GLB U16 -{pct:.3f}%',font=font(19,True),fill='#182b34')
 d.text((30,y+371),f'Actual U8 new source-nondegenerate UV collapses: {sum(z["actualUVFidelity"]["newCollapseCount"]for z in v8["actualSelectedRows"]):,}; flips {sum(z["actualUVFidelity"]["newFlipCount"]for z in v8["actualSelectedRows"]):,}. U16 0 / 0.',font=font(18),fill='#405761')
 d.line((25,y+400,1575,y+400),fill='#a0b1b7',width=2)
d.text((25,1400),'Original shader diagnostic (PC/Mobile) encodes mapped view normals; not authored appearance ground truth. Black error = identical.',font=font(16),fill='#405761')
save(board,'actual-active-uv-compact.jpg')
