"""Private frontal pose calibration for the supplied Manju bald turn.

Select a nearly frontal image by visible bilateral features, then de-roll it
using a single rigid rotation. Exact 3D yaw/pitch cannot be recovered from
these generated images. No calibrated image or source frame is a model
dependency. Pass only local silent source MP4; the script does not fetch it.
"""
import argparse,io,json,subprocess as sp
from pathlib import Path
from math import atan2,degrees
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from scipy import ndimage
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('render',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
def irises(im):
 h,w=im.shape[:2];s=w/360.;q=im.astype('int16');r,g,b=q.transpose(2,0,1)
 mask=(r-g>43)&(b-g>11)&(b-g<85)&(r-b>12)
 mask[:round(190*s)]=False;mask[round(294*s):]=False
 mask[:,:round(72*s)]=False;mask[:,round(290*s):]=False
 cc,n=ndimage.label(mask);o=[]
 for i,sl in enumerate(ndimage.find_objects(cc),1):
  if sl is None:continue
  y,x=np.where(cc[sl]==i);w0=sl[1].stop-sl[1].start;h0=sl[0].stop-sl[0].start
  if len(x)<60*s*s or w0<5*s or h0<10*s or h0>45*s:continue
  o.append(dict(area=len(x),x=float(x.mean()+sl[1].start),y=float(y.mean()+sl[0].start),w=w0,h=h0))
 return sorted(sorted(o,key=lambda q:q['area'],reverse=True)[:2],key=lambda q:q['x'])
def rank(im,n):
 eyes=irises(im)
 if len(eyes)<2:return None
 l,r=eyes;dx=r['x']-l['x'];dy=r['y']-l['y']
 if dx<45:return None
 roll=degrees(atan2(dy,dx));wr=min(l['w'],r['w'])/max(l['w'],r['w']);ar=min(l['area'],r['area'])/max(l['area'],r['area'])
 points=[];arr=im.astype('float32')
 for yy in range(95,164,6):
  line=arr[yy];bg=np.median(np.vstack((line[:25],line[-25:])),axis=0);xs=np.flatnonzero(np.linalg.norm(line-bg,axis=1)>19)
  if len(xs)>20:points.append((int(xs.min())+int(xs.max()))/2)
 off=(l['x']+r['x'])/2-float(np.median(points))
 score=abs(roll)*.18+abs(off)*.07+(1-wr)*3+(1-ar)*.5+max(0,84-dx)*.025
 return dict(score=score,frame=n,t=n/24,roll_deg=roll,iris_width_ratio=wr,iris_area_ratio=ar,eye_midpoint_minus_upper_cranium_px_half=off)
# Decode every presentation frame at half resolution to rank the original landmarks.
raw=sp.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf','scale=360:640','-f','rawvideo','-pix_fmt','rgb24','-threads','1','-'])
frames=np.frombuffer(raw,np.uint8).reshape(-1,640,360,3); candidates=[r for n,f in enumerate(frames) if (r:=rank(f,n)) is not None];candidates.sort(key=lambda x:x['score'])
best=candidates[0];n=best['frame']
src=Image.open(io.BytesIO(sp.check_output(['ffmpeg','-v','error','-i',str(a.video),'-map','0:v:0','-vf',f'select=eq(n\\,{n})','-frames:v','1','-threads','1','-f','image2pipe','-vcodec','png','-']))).convert('RGB')
assert n==0, 'Update the hand-observed center landmarks if the selected frame changes'
l,r=irises(np.asarray(src));L=np.array([l['x'],l['y']]);R=np.array([r['x'],r['y']]);mid=(L+R)/2;ang=-atan2(*(R-L)[::-1]);roll=-degrees(ang)
rot=src.rotate(roll,resample=Image.Resampling.BICUBIC,center=tuple(mid),fillcolor=(237,232,226));trans=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
def tr(q):return mid+trans@(np.array(q)-mid)
marks={'nose':(352,524),'mouth':(366.5,590),'chin':(372,653)}
mm={k:tr(q).tolist() for k,q in marks.items()};corrected=irises(np.asarray(rot));rr=degrees(atan2(corrected[1]['y']-corrected[0]['y'],corrected[1]['x']-corrected[0]['x']))
# The circular crown's highest silhouette point is not an anatomical
# forehead landmark. Estimate its vertical top from the actual rotated outline.
def top(im):
 a=np.asarray(im).astype('int16');m=(a.max(axis=2)<130);m[:75]=False;m[270:]=False;m[:,:160]=False;m[:,560:]=False
 ys=np.flatnonzero(m.sum(axis=1)>3);return float(ys[0])
t0=top(src);t1=top(rot);H0=marks['chin'][1]-t0;H1=mm['chin'][1]-t1
W,H=350,468;target=345;left=15;topgap=34
def crop(im,xc,yt,hh):
 k=hh/target;off=(xc-W*k/2,yt-topgap*k)
 return im.transform((W,H),Image.Transform.AFFINE,(k,0,off[0],0,k,off[1]),Image.Resampling.BICUBIC,fillcolor=(237,232,226)),k,off
rawtile,k0,o0=crop(src,mid[0],t0,H0);rtile,k1,o1=crop(rot,mid[0],t1,H1);model,km,om=crop(Image.open(a.render).convert('RGB'),280,48,406)
def xy(q,k,o):return ((q[0]-o[0])/k,(q[1]-o[1])/k)
# Show the residual central-axis error rather than warping it away.
def annotation(tile,pairs,cent,k,o):
 d=ImageDraw.Draw(tile)
 e=[xy(q,k,o) for q in pairs];d.line((*e[0],*e[1]),fill='#007b9b',width=2)
 for q in e:d.ellipse((q[0]-3,q[1]-3,q[0]+3,q[1]+3),outline='#007b9b',width=2)
 cc=[xy(q,k,o) for q in cent]
 d.line(cc,fill='#b7357b',width=2)
 for q in cc:d.ellipse((q[0]-2,q[1]-2,q[0]+2,q[1]+2),fill='#b7357b')
annotation(rawtile,[L,R],list(marks.values()),k0,o0)
annotation(rtile,[tr(L),tr(R)],list(mm.values()),k1,o1)
blend=Image.blend(rtile,Image.new('RGB',rtile.size,'white'),.47);dr=ImageDraw.Draw(blend)
def bounds(im,y):
 q=np.array(im)[y].astype(float);bg=np.median(np.vstack((q[:10],q[-10:])),axis=0);mask=(np.linalg.norm(q-bg,axis=1)>21)|(q.max(axis=1)<130)
 xs=np.flatnonzero(mask);return (xs[0],xs[-1]) if len(xs)>3 else None
# Trace unmarked source tiles: guide marks must not create false edges.
plain,_,_=crop(rot,mid[0],t1,H1)
for image,col in [(plain,'#c83c84'),(model,'#008797')]:
 last=None
 for yy in range(topgap+3,topgap+target-8):
  b=bounds(image,yy)
  if b is None:last=None;continue
  if last is not None and max(abs(last[j]-b[j]) for j in [0,1])<13:
   for j in [0,1]:dr.line((last[j],yy-1,b[j],yy),fill=col,width=2)
  last=b
out=Image.new('RGB',(16+4*(W+6),H+100),'#f6f2ef');d=ImageDraw.Draw(out);font=lambda n:ImageFont.truetype('DejaVuSans.ttf',n)
d.text((12,5),'Frontal pose calibration  /  R7 geometry unchanged',fill='#29283d',font=font(21))
d.text((12,33),f'Frame {n} at {n/24:.3f}s; measured eye-line roll {roll:.2f}°; rigid rotation only. No perspective warp.',fill='#635f70',font=font(15))
for i,(im,lbl) in enumerate([(rawtile,'Source / original'),(rtile,'Source / de-rolled'),(model,'True model / 0°'),(blend,'Source magenta / model cyan')]):
 x=8+i*(W+6);out.paste(im,(x,57));d.text((x+4,H+62),lbl,fill='#393649',font=font(16))
out.save(a.out/'frontal-calibration.jpg',quality=95)
res={'frames_examined':len(frames),'valid_bilateral_candidates':len(candidates),'best':best,'first_candidates':candidates[:12],'eyes_full_px':[l,r],'roll_full_deg':roll,'rotated_eyes_xy':[tr(L).tolist(),tr(R).tolist()],'redetected_residual_roll_deg':rr,'approximate_manual_face_axis_original':marks,'rotated_face_axis':mm,'crown_y_original':t0,'crown_y_rotated':t1,'height_original':H0,'height_rotated':H1,'head_geometry_changed':False,'yaw':'apparent near frontal; exact yaw not identifiable from generated clip'}
(a.out/'frontal-calibration.json').write_text(json.dumps(res,indent=2))
print(json.dumps({k:v for k,v in res.items() if k!='first_candidates'},indent=2))
