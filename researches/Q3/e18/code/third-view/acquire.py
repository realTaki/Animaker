"""Actual new 45-degree observed isolated lock only; fitter receives intervals, not depths."""
import os
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;W=D.parent;R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 st=time.monotonic();obs=json.loads((W/'observations/observed-controls.json').read_text());qual=json.loads((W/'qualification-receipt.json').read_text())
 assert sha(W/'final-private-seal.sha256')=='fcbb6dad01a53ba2eec6796de596d813b94cb666abb66adcb8d19ef047145f24'
 O=D/'observations';O.mkdir(exist_ok=True);rec=[];font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,22);sm=ImageFont.truetype(font,14);S=310
 board=Image.new('RGB',(3*S,S+85),'#eeeae2');draw=ImageDraw.Draw(board);draw.text((8,4),'Actual new 45° observation | same 11 spatial row stations',font=F,fill='#25435a');draw.text((8,32),'Same native lock, metric scale, row identities; third width estimates covariance, not hidden 3D points.',font=sm,fill='#25435a')
 for j,q in enumerate(obs['locks']):
  name=q['name'];sr=next(x for x in qual['sourceLockTruth']if x['name']==name);s0=W/'private-truth'/f'{name}.npz';assert sha(s0)==sr['privateTruthSha']
  a=np.load(s0);P,I=a['P'],a['I'];c0=q['cameras'][0];c=Camera(c0['target_m'],c0['picture_height_m'],45,0,(512,512));h,b,d=raster(c(P),I,c.size,one_sided=False);m=h>=0;im=Image.fromarray(clay(P,I,h,c));base=O/f'{name}-source45';im.save(str(base)+'-clay.png');Image.fromarray(m.astype('uint8')*255).save(str(base)+'-mask.png');dr=ImageDraw.Draw(im)
  rows=[]
  for r,s in zip(q['rowPairs'],q['stations']):
   y=r['row'];x=np.flatnonzero(m[y]);nr=0 if len(x)==0 else 1+int(np.sum(np.diff(x)>1))
   if nr!=1:rows.append({'row':y,'runs':nr,'valid':False});continue
   a,b=int(x[0]),int(x[-1]+1);h45=(b-a)*.5*c.span/512
   observed=(a+b)*.5;projected=c(np.array([s[:3]]))[0,0]
   rows.append({'row':y,'runs':nr,'valid':True,'interval':[a,b],'halfWidthM':h45,'observedMidpointPx':observed,'existingCenterProjectionPx':float(projected),'midpointMismatchPx':float(observed-projected)})
   dr.line((a,y,b,y),fill='#cc3544',width=2);dr.ellipse((observed-2,y-2,observed+2,y+2),fill='#2e75b6')
  ok=q['eligible']and len(rows)==11 and all(x['valid']for x in rows)
  rec.append({'name':name,'eligible':ok,'camera':c.describe(),'rowObservations':rows,'claySHA':sha(str(base)+'-clay.png'),'maskSHA':sha(str(base)+'-mask.png')})
  yy=60;board.paste(im.resize((S,S)),(j*S,yy));draw.text((j*S+4,yy+S+3),f'{name} | {sum(x["valid"]for x in rows)}/11 rows | {ok}',font=sm,fill='#25435a')
 (D/'new-observations.json').write_text(json.dumps({'scope':'exact actual isolated source raster width, no 3D source geometry supplied to fit','originalObservedControlsSHA':sha(W/'observations/observed-controls.json'),'elapsedAcquisitionSeconds':time.monotonic()-st,'locks':rec},indent=2)+'\n');board.save(D/'actual-third-view-observations.jpg',quality=92);print([(x['name'],x['eligible'],len(x['rowObservations']))for x in rec])
