"""Real image-space A/B of the neutral skull under a single rigid registration.
Do not resize yaw or individual landmarks. Source rows are measured once; an
independent shared yaw projection translates the real camera rows to source.
"""
import argparse,json,math,sys
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy import ndimage as nd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.turnaround.fit_cranium import prepare
def rendered(img):
 rgb=np.asarray(img.convert('RGB')).astype(float); bg=np.median(np.r_[rgb[:8].reshape(-1,3),rgb[-8:,:8].reshape(-1,3)],axis=0)
 mask=(np.linalg.norm(rgb-bg,axis=2)>28)
 c,num=nd.label(nd.binary_closing(mask,iterations=2));main=c==np.argmax(np.bincount(c.ravel())[1:])+1
 return nd.binary_fill_holes(main)
def image_contours(mask,dx,dy,H,scale): # output coordinates shared with source, in head heights
 Y,X=np.nonzero(mask);out={}
 for h in np.arange(.04,.981,.01):
  yf=mask.shape[0]*.5+(h+dy)*H;y=int(round(yf));xs=np.where(mask[y])[0];k=round(float(h),2)
  if len(xs):out[k]=[(float(xs[0])-mask.shape[1]*.5)/H+dx,(float(xs[-1])-mask.shape[1]*.5)/H+dx]
 return out
def make(src,raw,registration,old,new,out):
 out.mkdir(parents=True,exist_ok=True);R=raw['registration'];S=R['guide_h_px'];M=R['model_h_px'];q=registration['joint_registration'];c0,cx,cz=q['coefficients'];offY=q['y_model_to_source_in_head_heights']
 Y0=(177-640)/S;W=220;H=237;span=206;x0=W/2;y0=12;score={}
 def make_tile(im,dx,dy,fac):
  # shared reference coordinates: x=(px-cx)/H+dx; y=(py-cy)/H+dy.
  ww,hh=im.size;k=fac/span;return im.convert('RGB').transform((W,H),Image.Transform.AFFINE,(k,0,ww/2-fac*dx-x0*k,0,k,hh/2+fac*(Y0-dy)-y0*k),Image.Resampling.BICUBIC)
 for azs,name in [([0,-40,40,-90,90],'front-sides'),([-120,105,120,180],'quarter-back')]:
  sheet=Image.new('RGB',(112+len(azs)*W,54+H*4),(243,244,247));dot=ImageDraw.Draw(sheet);dot.text((12,10),'PILOT / one stationary head and one pose registration',fill='#222f40')
  labels=['Source video','Before','Shared cage','Guide / model'];[dot.text((8,54+row*H+86),l,fill='#263849') for row,l in enumerate(labels)]
  for i,az in enumerate(azs):
   entry=raw['views'][str(az)];f=entry['frame'];rho=np.deg2rad(az);dx=c0+cx*np.cos(rho)+cz*np.sin(rho)
   target=Image.open(src/f'{f:03d}.png');w0=target.width/720 # accepts uniformly downsampled sources
   target=make_tile(target,0,0,S*w0);cxr=entry['source_vault_center_x'];cy=entry['source_crown_y'];curve={round(h,2):[left+(cxr-360)/S,right+(cxr-360)/S] for h,left,right in entry['source_curve']}
   a=Image.open(old/f'{az}.png');b=Image.open(new/f'{az}.png');ab=[make_tile(v,dx,offY,M) for v in [a,b]]
   actual=[image_contours(rendered(v),dx,(cy-640)/S-offY,M,1) for v in [a,b]];xleft=112+i*W
   for row,p in enumerate([target,*ab]):sheet.paste(p,(xleft,54+row*H))
   dot.text((xleft+4,31),f'Frame {f} / est. yaw {az} deg',fill='#2a3551')
   z=Image.blend(ab[1].convert('L').convert('RGB'),Image.new('RGB',(W,H),'#ffffff'),.72);d=ImageDraw.Draw(z)
   for cur,color in [(actual[0],'#87919b'),(curve,'#00868c'),(actual[1],'#cc3047')]:
    for k in [0,1]:d.line([(x0+span*u[k],y0+span*(h+(cy-177)/S)) for h,u in sorted(cur.items())],fill=color,width=1)
   sheet.paste(z,(xleft,54+3*H));score[az]={}
   for label,(low,hi) in {'upper-vault':(.08,.42),'side-band':(.46,.53),'lower-cheek':(.80,.91)}.items():
    pairs=[(h,k) for h in curve if low<=h<=hi and h in actual[0] and h in actual[1] for k in [0,1] if (label=='upper-vault' or abs(az)<5 or abs(az)<120 and (k==0)==(az>0))]
    if pairs:score[az][label]=[round(148*np.mean([abs(c[h][k]-curve[h][k]) for h,k in pairs]),3) for c in actual]
  sheet.save(out/(name+'.jpg'),quality=93)
 (out/'measured.json').write_text(json.dumps({'unit':'pixels per 148px reference head. Paired before/after; see excluded neck and ears.','sameRegistration':q,'scores':score},indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser();[p.add_argument(k,type=Path) for k in ['sourceFrames','sourceCurves','registration','before','after','output']];a=p.parse_args()
 make(a.sourceFrames,json.loads(a.sourceCurves.read_text()),json.loads(a.registration.read_text()),a.before,a.after,a.output)
