from pathlib import Path
import json,collections,cv2,hashlib,os
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path('.');B=Path(os.environ['PILOT_BASELINE']);R=Path(os.environ['ANIMAKE_REPO'])
proc=json.load(open('compressed.json'))
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
F=ImageFont.truetype(font,21);S=ImageFont.truetype(font,17);T=ImageFont.truetype(font,27)
a=Image.open(B/'final2.png').convert('RGB');b=Image.open('compressed.png').convert('RGB')
ad=Image.open(B/'details.png').convert('RGB');bd=Image.open('compressed-details.png').convert('RGB')
source=Image.open(R/'tasks/pilot/inputs/views/body/full-body-four-view.png').convert('RGB')
def mask(im,bg=None,threshold=13):
 a=np.array(im).astype(float)
 if bg is None:bg=np.median(np.r_[a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:5].reshape(-1,3),a[:,-5:].reshape(-1,3)],axis=0)
 m=(np.linalg.norm(a-bg,axis=2)>threshold).astype(np.uint8);n,l,st,_=cv2.connectedComponentsWithStats(m,8);m=(l==1+np.argmax(st[1:,4])).astype(np.uint8)
 n,l,st,_=cv2.connectedComponentsWithStats(1-m,8)
 for i in range(1,n):
  x,y,w,h,c=st[i]
  if x>0 and y>0 and x+w<m.shape[1]and y+h<m.shape[0]:m[l==i]=1
 return m
def normalize(m):
 y,x=np.where(m);lo,hi=y.min(),y.max();cx=np.where(m[lo:lo+max(3,int((hi-lo)*.12))+1]>0)[1].mean();s=408/(hi-lo+1)
 M=np.array([[s,0,126-s*cx],[0,s,10-s*lo]],float);return cv2.warpAffine(m,M,(252,435),flags=cv2.INTER_NEAREST)
def iou(a,b):return float((a&b).sum()/(a|b).sum())
body=[]
for i,d in enumerate([0,45,90,180]):
 x=a.crop((420*i,0,420*(i+1),375));y=b.crop((420*i,0,420*(i+1),375));body.append({'yaw':d,'sameCameraBaselineIoU':iou(mask(x,[241,239,235]),mask(y,[241,239,235]))})
source_result=[]
for idx,box in [(0,(65,8,535,825)),(2,(570,8,853,825)),(3,(850,8,1290,825))]:
 m=normalize(mask(source.crop(box),threshold=23));x=normalize(mask(a.crop((420*idx,0,420*(idx+1),375)),[241,239,235]));y=normalize(mask(b.crop((420*idx,0,420*(idx+1),375)),[241,239,235]));source_result.append({'yaw':[0,45,90,180][idx],'baseline':iou(m,x),'compressed':iou(m,y)})
q0=json.load(open(B/'final2-qa.json'));q1=json.load(open('compressed-qa.json'));p0=json.load(open(B/'posed-qa.json'));p1=json.load(open('pose-qa.json'))
def new(x,y,field):
 f=lambda z:{tuple(sorted([p['A'],p['B']]))for p in z[field]}
 return sorted(f(y)-f(x))
newpairs={'rest':new(q0,q1,'strictCross'),'poses':[{'clip':p['clip'],'t':p['t'],'pairs':new(o,p,'cross')}for o,p in zip(p0['poses'],p1['poses'])]}
counts=collections.defaultdict(lambda:[0,0])
for p in proc['meshes']:counts[p['part']][0]+=p['originalT'];counts[p['part']][1]+=p['T']
results={'sameCameraBody':body,'sourceNominal':source_result,'semanticT':dict(counts),'newNamedPairs':newpairs,'gate':{'softTarget25k':proc['afterT']<=25000,'sameCameraMinIoU':min(x['sameCameraBaselineIoU']for x in body)>=.97,'sourceMeanNoninferior':bool(np.mean([x['compressed']-x['baseline']for x in source_result])>=-.02),'noNewNamedContacts':not newpairs['rest'] and not any(x['pairs']for x in newpairs['poses']),'noIndividualSelf':sum(p.get('strictSelf')or 0 for p in q1['parts'])==0 and not any(p['self']for p in p1['poses']),'noExpectedClosureLoss':all(not p['expectedClosed']or p['boundaryEdges']==0 for p in q1['parts']),'visualNoNewMaterialOrShapeDefects':False},'diagnostic':'Actual collar skin penetration visible and actual torso/top strict pair count rises 197→289; no further optimization.'}
results['decision']='REJECT';Path('result.json').write_text(json.dumps(results,indent=2))
W,H=1380,1450;im=Image.new('RGB',(W,H),'#fafaf8');d=ImageDraw.Draw(im);d.text((18,10),'Pilot budget arm — 34,752 → 25,646 triangles (−26.2%)',fill='#243247',font=T);d.text((18,47),'Same native GLB renderer and cameras. Topology / retained motion pass; new visible layer failure, REJECT.',fill='#9d2e27',font=F)
# front / 45 / side / back actual color before-after.
for i,c in enumerate(body):
 x=15+i*342;d.text((x,85),f"{c['yaw']}° · raw silhouette IoU {c['sameCameraBaselineIoU']:.4f}",font=S,fill='#28394c')
 for j,src in enumerate([a,b]):
  panel=src.crop((420*i,0,420*(i+1),375));panel=panel.crop((70,0,350,375));panel.thumbnail((162,245));im.paste(panel,(x+j*167,111));d.text((x+14+j*167,355),['Baseline','Reduced'][j],font=S,fill='#293546')
# raw actual head clay/wire, neck defect and same native pose
y=391;d.text((17,y),'Actual bald wire: reduction above brow and back skull; protected eye rims remain. New top/collar penetration visible.',font=F,fill='#293546')
for i,(ang,idx) in enumerate([(0,0),(45,1),(90,2)]):
 x=15+i*452;d.text((x,y+32),f'{ang}°  original / reduced',font=S,fill='#354659')
 for j,img0 in enumerate([ad,bd]):
  panel=img0.crop((420*idx+35,375,420*(idx+1)-35,750));panel.thumbnail((214,240));im.paste(panel,(x+j*218,y+55))
y=700;d.text((17,y),'Visible defect close-up (actual color). Left: original; right: compressed. Boxes highlight skin leaking through black top.',font=F,fill='#9d2e27')
# actual bare color front-oblique and back, collar at 286..375 row.
for i,k in enumerate([0,1,3]):
 x=18+i*452
 for j,img0 in enumerate([ad,bd]):
  box=(420*k+95,278,420*k+325,375);panel=img0.crop(box).resize((214,90));im.paste(panel,(x+j*218,y+37))
  if j==1:d.rectangle((x+218,y+37,x+430,y+126),outline='#ba4432',width=3)
 d.text((x,y+132),f'{[0,45,180][i]}° same actual camera',font=S,fill='#354659')
# semantic count bars
y=872;d.text((17,y),'Actual semantic triangle counts (blue = baseline, green = reduced)',font=F,fill='#28394c')
mx=max(v[0]for v in counts.values())
for i,(k,v) in enumerate(sorted(counts.items(),key=lambda q:-q[1][0])):
 yy=y+40+i*59;d.text((25,yy+6),k,font=F,fill='#303a47');x=178;ww=900
 d.rectangle((x,yy,x+int(ww*v[0]/mx),yy+14),fill='#647d9a');d.rectangle((x,yy+17,x+int(ww*v[1]/mx),yy+32),fill='#4d9982')
 d.text((1110,yy+7),f'{v[0]:,} → {v[1]:,}',font=F,fill='#28394c')
d.text((18,H-28),'Exact sampled retained vertex positions/rig/UVs preserved. New hair pair at rest + all four samples; torso/top 197→289 strict pairs.',font=S,fill='#9c2c22')
im.save('budget-comparison.jpg',quality=91,optimize=True);print(json.dumps(results,indent=2))
