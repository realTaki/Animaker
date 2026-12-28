from PIL import Image,ImageDraw,ImageFont
import numpy as np,cv2,json,sys,hashlib
from pathlib import Path
R=Path(sys.argv[1]);D=Path(__file__).parent
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
F=ImageFont.truetype(font,18);T=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,15)
src=Image.open(R/'tasks/pilot/inputs/views/body/full-body-four-view.png').convert('RGB')
new=Image.open(D/'final2.png').convert('RGB');old=Image.open(D/'previous.png').convert('RGB')
hair=Image.open(R/'tasks/pilot/inputs/views/head-with-hair/head-eight-view.png').convert('RGB')
def load_mask(im,bg=None,threshold=26):
 a=np.array(im).astype(float)
 if bg is None:bg=np.median(np.r_[a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:5].reshape(-1,3),a[:,-5:].reshape(-1,3)],axis=0)
 x=(np.linalg.norm(a-bg,axis=2)>threshold).astype(np.uint8)
 n,labels,stats,cent=cv2.connectedComponentsWithStats(x,8);k=1+np.argmax(stats[1:,4]);x=(labels==k).astype('uint8')
 # Exterior silhouette only; remove enclosed texture-color islands, preserve gaps connected to exterior.
 n,l,st,ce=cv2.connectedComponentsWithStats((1-x).astype(np.uint8),8)
 for i in range(1,n):
  xx,yy,ww,hh,aa=st[i]
  if xx>0 and yy>0 and xx+ww<x.shape[1] and yy+hh<x.shape[0]:x[l==i]=1
 return x
def normalize(im,mask,W=252,H=435,span=408):
 z,y=np.where(mask>0);lo,hi=int(z.min()),int(z.max());head_y=lo+max(3,int((hi-lo)*.12));x0=(np.where(mask[lo:head_y+1]>0)[1]).mean()
 ratio=span/(hi-lo+1);dx=W/2-ratio*x0;dy=10-ratio*lo;M=np.array([[ratio,0,dx],[0,ratio,dy]],float)
 p=cv2.warpAffine(np.asarray(im),M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(241,239,235));q=cv2.warpAffine(mask,M,(W,H),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
 return Image.fromarray(p),q,{'span_from_px':hi-lo+1,'crown_center_x':x0,'scale':ratio}
def metr(a,b):
 u=(a|b).sum();i=(a&b).sum();return float(i/u)
def overlay(a,b):
 z=np.zeros(a.shape+(3,),dtype=np.uint8);z[:]=[245,245,243];z[a>0]=[226,120,109];z[b>0]=[76,170,192];z[(a&b)>0]=[198,204,210]
 for q,c in [(a,(175,43,35)),(b,(16,117,150))]:
  contours,_=cv2.findContours(q,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(z,contours,-1,c,1)
 return Image.fromarray(z)
W=1100;H=1840;board=Image.new('RGB',(W,H),'#f8f8f6');d=ImageDraw.Draw(board)
d.text((18,8),'PILOT — independent rebuild vs actual reference and prior model',fill='#242932',font=T)
d.text((18,37),'Same Three.js cameras for both GLBs · nominal AI reference pose; height and crown-centre registration only',fill='#48535e',font=sm)
cols=[16,285,554,823];labs=['Reference view','Previous · 311,272 T','Rebuild · 34,752 T','Overlay: reference / rebuild']
for x,k in zip(cols,labs):d.text((x,68),k,font=F,fill='#263646')
rows=[('Front nominal 0°',(65,8,535,825),0),('Profile nominal +90°',(570,8,853,825),2),('Back nominal 180°',(850,8,1290,825),3)]
rec=[]
for r,(label,box,c) in enumerate(rows):
 y=98+r*460;d.text((16,y),label,font=F,fill='#253244')
 im=src.crop(box);sf=load_mask(im,threshold=23)
 a,m,aspec=normalize(im,sf)
 if not m.any():raise ValueError('empty source')
 v0=old.crop((420*c,0,420*(c+1),375));v1=new.crop((420*c,0,420*(c+1),375))
 b,n,bspec=normalize(v0,load_mask(v0,[241,239,235],13));e,q,cspec=normalize(v1,load_mask(v1,[241,239,235],13))
 for x,z in zip(cols,[a,b,e,overlay(m,q)]):board.paste(z,(x,y+26))
 score0=metr(m,n);score1=metr(m,q);rec.append({'view':label,'previous_iou':score0,'rebuilt_iou':score1,'registration':[aspec,bspec,cspec]})
 d.text((825,y+26+412),f'old IoU {score0:.3f} | rebuild {score1:.3f}',fill='#1f3c4a',font=sm)
# The head comparison is separately cropped actual source + actual loaded model (not a fitted render).
y=1482;d.text((17,y),'Head close-up · front and +45° · shape and hair remain provisional',font=F,fill='#263646')
for i,(c,box) in enumerate([(0,(28,0,455,410)),(1,(885,0,1335,410))]):
 x=i*550
 f=hair.crop(box);f.thumbnail((173,290));board.paste(f,(x+12,y+50))
 for k,img in enumerate([old,new]):
  v=img.crop((420*c,750,420*(c+1),1125));v.thumbnail((173,290));board.paste(v,(x+190+k*177,y+50))
 for k,name in enumerate(['Reference','Previous','Rebuild']):d.text((x+12+k*178,y+26),name,font=sm,fill='#253244')
d.text((14,H-22),'Source sheets are generated design references, not calibrated truth. IoU is a descriptive contour alignment, not an art gate.',font=sm,fill='#3d4d5b')
board.save(D/'comparison.jpg',quality=91,optimize=True)
(D/'contour-comparison.json').write_text(json.dumps({'method':'approximate color mask; largest component, fill enclosed areas for external silhouette; fixed height and crown centre alignment; same actual stock camera for both models','scope':'three nominal view body source, not calibrated truth','observations':rec},indent=2))
print(rec)
