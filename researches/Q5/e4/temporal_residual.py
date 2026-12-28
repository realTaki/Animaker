"""Scored real-video temporal comparison. Deterministic CPU, no training."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2 as cv,numpy as np
from scipy.ndimage import binary_fill_holes
from PIL import Image,ImageDraw,ImageFont

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def percentile(a,q):return float(np.quantile(np.asarray(a),q,method='higher')) if len(a) else None
def prep(a,box):
 x0,y0,x1,y1=box;a=a[y0:y1,x0:x1];h,w=a.shape[:2];s=512/max(h,w);a=cv.resize(a,(round(w*s),round(h*s)),interpolation=cv.INTER_AREA)
 n=max(4,round(a.shape[1]*.04));border=np.concatenate([a[:,:n],a[:,-n:]],axis=1);bg=np.median(border.astype(np.float32),axis=1,keepdims=True)
 m=np.linalg.norm(a.astype(np.float32)-bg,axis=2)>18
 m=cv.morphologyEx(m.astype(np.uint8),cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
 m=binary_fill_holes(m)
 cnt,L,stats,_=cv.connectedComponentsWithStats(m.astype(np.uint8),8)
 m=np.isin(L,[k for k in range(1,cnt) if stats[k,cv.CC_STAT_AREA]>=12])
 return a,m
def score(diff,valid):
 vals=[];h,w=valid.shape
 for y in range(0,h,16):
  for x in range(0,w,16):
   k=valid[y:y+16,x:x+16]
   if int(k.sum())>=32:vals.append(float(diff[y:y+16,x:x+16][k].mean()))
 return percentile(vals,.95),len(vals)
def optical(a,b):
 A=cv.cvtColor(a,cv.COLOR_BGR2GRAY);B=cv.cvtColor(b,cv.COLOR_BGR2GRAY)
 return cv.calcOpticalFlowFarneback(A,B,None,.5,3,15,3,5,1.2,0)
def warp_dir(a,b,ma,mb,f,back):
 h,w=ma.shape;X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
 x=X+f[:,:,0];y=Y+f[:,:,1];ok=(x>=0)&(y>=0)&(x<=w-1)&(y<=h-1)
 def remap(v,nearest=False):return cv.remap(v,x,y,cv.INTER_NEAREST if nearest else cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT,borderValue=0)
 b1=remap(b);m2=remap(mb.astype(np.uint8),True)>0
 d=np.abs(a.astype(np.float32)-b1.astype(np.float32)).mean(2)/255
 fb=np.linalg.norm(f+remap(back),axis=2)
 d1=cv.distanceTransform(ma.astype(np.uint8),cv.DIST_L2,5);d2=remap(cv.distanceTransform(mb.astype(np.uint8),cv.DIST_L2,5))
 mutual=ok&ma&m2
 confident=mutual&(d1>2.5)&(d2>2.5)&(fb<=1.5)
 base,n1=score(d,mutual);rob,n2=score(d,confident)
 cov=float(confident.sum()/max(1,ma.sum()));mut_cov=float(mutual.sum()/max(1,ma.sum()));mag=np.linalg.norm(f,axis=2)
 motion={'median':percentile(mag[ma],.5),'q90':percentile(mag[ma],.9)}
 return dict(B=base,C=rob,cov=cov,mutual_cov=mut_cov,tiles_B=n1,tiles_C=n2,motion=motion), (d,confident,mutual)
def aggregate_pair(a,b,ma,mb):
 raw=np.abs(a.astype(np.float32)-b.astype(np.float32)).mean(2)/255
 A,atiles=score(raw,ma|mb)
 f=optical(a,b);bk=optical(b,a)
 q1,diag1=warp_dir(a,b,ma,mb,f,bk);q2,diag2=warp_dir(b,a,mb,ma,bk,f)
 mean=lambda z:float(np.mean(z)) if all(x is not None for x in z) else None
 B=mean([q1['B'],q2['B']]);C=mean([q1['C'],q2['C']]);cov=min(q1['cov'],q2['cov'])
 res=dict(A=A,B=B,C=C if cov>=.60 else None,C_uncensored=C,C_min_coverage=cov,B_min_coverage=min(q1['mutual_cov'],q2['mutual_cov']),raw_valid_tiles=atiles,forward=q1,reverse=q2)
 return res,(raw,diag1,diag2)
def plot(a,b,ma,mb,raw,diag,qi,filename):
 h,w=ma.shape;font=ImageFont.load_default(size=15);scale=280/h;W=round(w*scale);H=280
 Board=Image.new('RGB',(5*W, H+42),(21,23,27));dr=ImageDraw.Draw(Board)
 cols=[('Actual before',Image.fromarray(cv.cvtColor(a,cv.COLOR_BGR2RGB))),('Actual after',Image.fromarray(cv.cvtColor(b,cv.COLOR_BGR2RGB)))]
 dr.text((5,4),f"Frames {qi['frames'][0]}→{qi['frames'][1]} | A raw {qi['A']:.3f}, B warp {qi['B']:.3f}, C gated {qi['C'] if qi['C'] is None else round(qi['C'],3)} | unknown shown gray",font=font,fill='white')
 def color(d,g):
  z=np.clip(d/0.18,0,1);z=cv.applyColorMap((z*255).astype(np.uint8),cv.COLORMAP_INFERNO);z=cv.cvtColor(z,cv.COLOR_BGR2RGB);z[~g]=[105,108,116];return Image.fromarray(z)
 d,c,m=diag
 cols += [('Raw residual',color(raw,ma|mb)),('Warp residual',color(d,m)),('Visibility-gated',color(d,c))]
 for j,(label,im)in enumerate(cols):dr.text((j*W+5,24),label,font=font,fill='white');Board.paste(im.resize((W,H),Image.Resampling.LANCZOS),(j*W,42))
 Board.save(filename,quality=94,optimize=True)
def run(video,roster,out):
 cv.setNumThreads(2);start=time.monotonic()
 rec=json.loads(roster.read_text());wanted=set(f for w in rec['windows']for p in w['pairs']for f in p)
 assert sha(video)==rec['source_sha256']
 cap=cv.VideoCapture(str(video));F={};i=0
 while True:
  ok,b=cap.read()
  if not ok:break
  if i in wanted:F[i]=b
  i+=1
 assert i==720 and set(F)==wanted
 R=[]
 for w in rec['windows']:
  A,B=w['frames_inclusive'];prepared={j:prep(F[j],w['crop_xyxy'])for j in range(A,B+1)}
  for f,g in w['pairs']:
   a,ma=prepared[f];b,mb=prepared[g]
   q,(raw,di,dj)=aggregate_pair(a,b,ma,mb);q.update(window=w['name'],scope=w['scope'],frames=[f,g]);R.append(q)
   # Known (prior-to-scoring) discovery and ordinary reveal controls; no post-hoc selection.
   if f in [568,179,339,655,636]:
    plot(a,b,ma,mb,raw,di,q,out/f'diagnostic-{f}-{g}.jpg')
 ret={'scope':'Actual unlabelled pair scores; no reviewer data read. Scores frozen before conferencing','video_sha256':sha(video),'roster_sha256':sha(roster),'code_sha256':sha(__file__),'opencv':cv.__version__,'numpy':np.__version__,'seconds':time.monotonic()-start,'rows':R}
 (out/'unlabelled-pair-scores.json').write_text(json.dumps(ret,indent=2,allow_nan=False)+'\n')
 print('pairs',len(R),'wall',ret['seconds'],'SHA',sha(out/'unlabelled-pair-scores.json'),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--video',type=Path,required=True);p.add_argument('--roster',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);run(a.video,a.roster,a.out)
