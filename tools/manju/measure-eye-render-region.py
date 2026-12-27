"""Diagnostic actual image aperture and upper ink marks on accepted bare
source cameras. Use a near-red-iris local coordinate in each real image,
not a warp. White/pink/black threshold masks are imperfect illustrations;
an isolated color mask is not proof of geometric/aesthetic correctness.
Combined aperture, red iris and ink are reported separately."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('calibration',type=Path);p.add_argument('renders',type=Path);p.add_argument('out',type=Path);p.add_argument('--before',required=True);p.add_argument('--after',required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'base/fitting'));from multiview import decode_local_video
D=json.loads(a.calibration.read_text());cfg=D['config'];H=cfg['head_height_px'];T=460/1.75;step=1.75*H/460;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H;roi=[round((v-(left if i%2==0 else top))/step) for i,v in enumerate(cfg['iris_roi'])]
frames=decode_local_video(a.video,360,640)
def raw(n):return Image.fromarray(frames[n]).transform((460,460),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226))
def irises(im):
 a=np.array(im).astype(int);r,g,b=a.transpose(2,0,1);m=(r-g>40)&(b-g>6)&(r-b>10)&(b-g<100);l,t,rr,bot=roi;q=np.zeros_like(m);q[t:bot,l:rr]=True;m&=q;m=ndimage.binary_closing(m,iterations=1);cc,n=ndimage.label(m);out=[]
 for i,sl in enumerate(ndimage.find_objects(cc),1):
  if sl is None:continue
  y,x=np.where(cc[sl]==i);ww=sl[1].stop-sl[1].start;hh=sl[0].stop-sl[0].start
  if len(x)<30 or ww<4 or hh<7:continue
  out.append((float(x.mean()+sl[1].start),float(y.mean()+sl[0].start),ww,hh,len(x)))
 return sorted(sorted(out,key=lambda r:-r[4])[:2],key=lambda r:r[0])
def measure(im,z):
 x,y,w,h,n=z;ar=np.array(im).astype(int);r,g,b=ar.transpose(2,0,1)
 # generous image crop but only use connected visible colors touching the
 # actual iris. Skin and offwhite unrelated crop pixels not included.
 l=max(0,round(x-.16*T));rr=min(460,round(x+.16*T));t=max(0,round(y-.11*T));bot=min(460,round(y+.10*T))
 R,G,B=r[t:bot,l:rr],g[t:bot,l:rr],b[t:bot,l:rr]
 red=(R-G>40)&(B-G>6)&(R-B>10)&(B-G<100)
 white=(R>198)&(G>192)&(B>190)&(R-B<25)&(G-B<17)
 union=ndimage.binary_closing(red|white,iterations=1);cc,k=ndimage.label(union);sel=[]
 # Select only actual contiguous sclera/iris components intersecting red
 for j in range(1,k+1):
  q=cc==j
  if (q&red).sum()>5:sel.append(q)
 mask=np.logical_or.reduce(sel) if sel else red
 yy,xx=np.where(mask);area=len(xx)
 # Dark upper mark: widest connected dark component above iris centre,
 # not whole face, lipstick, eyebrow, or every dark pixel.
 ymax=min(bot,round(y+.012*T));I=ar[t:ymax,l:rr];gray=.299*I[:,:,0]+.587*I[:,:,1]+.114*I[:,:,2];dark=gray<117;lab,count=ndimage.label(dark);cand=[]
 for j in range(1,count+1):
  Y,X=np.where(lab==j)
  if len(X)>4:cand.append((np.ptp(X)+1,len(X),Y,X))
 if cand:
  ink_w,ink_area,Y,X=max(cand,key=lambda q:(q[0],q[1]));ink_mean=ink_area/max(1,ink_w)
 else:ink_w=ink_area=ink_mean=0
 return {'iris_w_px':w,'iris_h_px':h,'iris_red_px':n,'aperture_w_px':int(np.ptp(xx)+1) if area else 0,'aperture_h_px':int(np.ptp(yy)+1) if area else 0,'aperture_px':area,'upper_dark_w_px':int(ink_w),'upper_dark_px':int(ink_area),'upper_dark_mean_thickness_px':float(ink_mean)}
R=[];F=[]
for v in D['fit']+D['holdout']:
 yaw=(v['yaw_deg']+180)%360-180;n=v['frame'];ay=abs(yaw)
 if ay>75:continue
 ims=[raw(n),Image.open(a.renders/f'{a.before}-{n}.png').convert('RGB'),Image.open(a.renders/f'{a.after}-{n}.png').convert('RGB')];Z=[irises(im) for im in ims]
 if not all(Z):continue
 if 30<=ay<=75:
  # Far-iris presence and size: no component is zero visible pixels,
  # not a guessed camera-dependent patch. Less than 30 pixels is below
  # the same diagnostic threshold on both model and reference.
  far=[q[0 if yaw>0 else -1] if len(q)>1 else None for q in Z]
  F.append({'frame':n,'split':v['split'],'yaw_deg':yaw,**{key:{'visible':z is not None,'red_px':0 if z is None else z[-1],'w_px':0 if z is None else z[2],'h_px':0 if z is None else z[3]} for key,z in zip(['raw','old','new'],far)}})
 if ay<25 and all(len(q)==2 for q in Z):pairs=[[z[i] for z in Z] for i in [0,1]]
 else:pairs=[[z[-1 if yaw>0 else 0] for z in Z]]
 for z in pairs:R.append({'frame':n,'split':v['split'],'yaw_deg':yaw,'raw':measure(ims[0],z[0]),'old':measure(ims[1],z[1]),'new':measure(ims[2],z[2])})
summary={}
keys=list(R[0]['raw'])
for split in ['fit','holdout']:
 q=[r for r in R if r['split']==split];summary[split]={'n':len(q)}
 for k in keys:
  summary[split][k]={s:float(np.mean([r[s][k] for r in q])) for s in ['raw','old','new']}
  summary[split][k].update(old_mae=float(np.mean([abs(r['old'][k]-r['raw'][k]) for r in q])),new_mae=float(np.mean([abs(r['new'][k]-r['raw'][k]) for r in q])))
farSummary={}
for split in ['fit','holdout']:
 q=[r for r in F if r['split']==split]
 farSummary[split]={'n':len(q)}
 for k in ['visible','red_px','w_px','h_px']:
  if not q:continue
  farSummary[split][k]={key:float(np.mean([r[key][k] for r in q])) for key in ['raw','old','new']}
  farSummary[split][k].update(old_mae=float(np.mean([abs(r['old'][k]-r['raw'][k]) for r in q])),new_mae=float(np.mean([abs(r['new'][k]-r['raw'][k]) for r in q])))
a.out.write_text(json.dumps({'summary':summary,'rows':R,'far_summary':farSummary,'far_rows':F},indent=2));print(json.dumps({'near':summary,'far':farSummary},indent=2))
