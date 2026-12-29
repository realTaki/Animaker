"""Actual ordinary native stock and fixed optic visible texture readback."""
import json,hashlib,sys
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB,join
from base.qa.render_views import Camera,raster
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
g=json.loads((D/'geometry-receipt.json').read_text());stock=json.loads((D/'stock.json').read_text());assert stock['inputSHA256']=={'neutral':g['source_sha256'],'blink':g['candidate_sha256']} and stock['screenshotSHA256']==sha(D/'stock.png');assert stock['backend']=='Three r179 GLTFLoader native stock actual'
I=np.asarray(Image.open(D/'stock.png').convert('RGB'));W,H=320,380;fs=[0,45,70,90];assert I.shape==(10*H,4*W,3)
prior=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_BLINK_WORK}'));J=np.asarray(Image.open(prior/'stock.png').convert('RGB'));receipt=json.loads((prior/'stock.json').read_text());assert receipt['screenshotSHA256']==sha(prior/'stock.png')
assert np.array_equal(I[:H],J[:H])and np.array_equal(I[5*H:6*H],J[5*H:6*H])
B=PosedGLB(D/'candidate.glb');acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')))
states={}
for w in (0.,.5,1.):
 pp=[p for p in B.parts(morphs={'Blink':w})if not p.name.startswith('hair.')];P,F,o=join(pp);offset=np.r_[0,np.cumsum([len(p.triangles)for p in pp])];di={p.name:i for i,p in enumerate(pp)};states[w]={}
 for i,f in enumerate(fs):
  C=Camera([0,1.45,0],.38,float(acq['yaw'][f]),0,(H,W));hit,_,_=raster(C(P),F,C.size,np.array([not p.two_sided for p in pp])[o]);group={}
  for s in ('R','L'):
   k=di[f'eye.{s}/0'];m=(hit>=offset[k])&(hit<offset[k]+396);b=(hit>=offset[k]+396)&(hit<offset[k+1]);group[s]=(m,b,hit)
  states[w][f]=group
rows=[]
for i,f in enumerate(fs):
 row={'frame':f,'eyes':{}}
 for name,a,b in [('color',0,1),('clay',5,6)]:
  p=I[a*H:(a+1)*H,i*W:(i+1)*W];q=I[b*H:(b+1)*H,i*W:(i+1)*W];d=np.abs(p.astype(int)-q.astype(int));row[f'old_vs_new_neutral_{name}']={'changed_pixels':int(np.any(d,axis=2).sum()),'mean_channel':float(d.mean()),'max_channel':int(d.max())}
 im0=I[H:2*H,i*W:(i+1)*W]
 for s in ('R','L'):
  m,back,h=states[0.][f][s];d={}
  for w,j in ((.5,2),(1.,3)):
   im=I[j*H:(j+1)*H,i*W:(i+1)*W];q,k,hh=states[w][f][s];same=m&q&(h==hh);v=np.abs(im.astype(int)-im0.astype(int));pp={}
   for e in (0,1,2):
    mm=binary_erosion(same,iterations=e)if e else same
    pp[str(e)]={'pixels':int(mm.sum()),'RGB_exact':bool(np.array_equal(im0[mm],im[mm]))if mm.any()else None,'RGB_max_channel':int(v[mm].max())if mm.any()else None,'RGB_mean_channel':float(v[mm].mean())if mm.any()else None}
   d[str(w)]={'visible_front_pixels':int(q.sum()),'same_original_front_facet_pixels_with_erosion':pp,'posterior_visible_pixels':int(k.sum())}
  row['eyes'][s]=d
 rows.append(row)
out={'scope':'Actual native stock default neutral compare and stationary front optic pixel readback. CPU native owner/facet support with erode0/1/2; strong thin slit can have zero certified interior. No color-based inferred closure.','stock_sha256':sha(D/'stock.png'),'stock_receipt_sha256':sha(D/'stock.json'),'prior_partial_stock_sha256':sha(prior/'stock.png'),'original_neutral_stock_rows_exact_to_prior':True,'native_new_default_to_return_color_clay_all4_exact':all(np.array_equal(I[a*H:(a+1)*H],I[b*H:(b+1)*H])for a,b in ((1,4),(6,9))),'native_view_rows':rows}
(D/'appearance-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-top*mag]])
def font(n,b=False):
 return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',n)
def make(path,zoom):
 cw,ch=(390,200)if zoom else(320,284);gap=7;left=16;tb=87;lab=26;cnt=10
 board=Image.new('RGB',(left*2+4*cw+3*gap,tb+cnt*(ch+lab)+95),(249,249,247));d=ImageDraw.Draw(board)
 d.text((left,8),'Manju actual native independent static optic · lid coverage, skin failure',font=font(29,True),fill='#263b40')
 d.text((left,45),'Same real neutral source and native cameras. Previous painted-disk squash vs this actual skin lid, fixed optic P/I/UV; strong rejected.',font=font(16),fill='#40575c')
 for j,f in enumerate(fs):
  ix=int(np.flatnonzero(acq['frames']==f)[0]);src=cv2.warpAffine(acq['rgb'][ix],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(249,249,247))
  ims=[src,I[H:2*H,j*W:(j+1)*W],I[2*H:3*H,j*W:(j+1)*W],J[3*H:4*H,j*W:(j+1)*W],I[3*H:4*H,j*W:(j+1)*W],I[4*H:5*H,j*W:(j+1)*W],I[6*H:7*H,j*W:(j+1)*W],I[7*H:8*H,j*W:(j+1)*W],I[8*H:9*H,j*W:(j+1)*W],I[9*H:10*H,j*W:(j+1)*W]]
  labels=[f'Ref neutral f{f}, yaw {float(acq["yaw"][f]):.0f}°','New independent neutral','Independent half','Previous partial disk-warp strong','Independent near-closed strong REJECT','Return color','New neutral clay','Half clay','Strong clay REJECT','Return clay']
  mask=states[0.][f]['R'][0]|states[0.][f]['L'][0];ys,xs=np.where(mask)
  crop=(max(0,int(xs.min())-23),max(0,int(ys.min())-27),min(W,int(xs.max())+24),min(H,int(ys.max())+28))if zoom else (0,0,cw,ch)
  for r,(raw,label) in enumerate(zip(ims,labels)):
   im=Image.fromarray(raw).crop(crop);scale=min(cw/im.width,ch/im.height);iw,ih=round(im.width*scale),round(im.height*scale);im=im.resize((iw,ih),Image.Resampling.BICUBIC);xx=left+j*(cw+gap);yy=tb+r*(ch+lab)
   board.paste(im,(xx+(cw-iw)//2,yy+lab+(ch-ih)//2));d.rectangle((xx,yy,xx+cw,yy+lab),fill='#f4dfd8'if r in(4,8)else '#e7e6e3');d.text((xx+5,yy+3),label,font=font(16,True),fill='#8b382a'if r in (4,8)else '#30474b')
 d.text((left,tb+cnt*(ch+lab)+8),'Static original optical visibility front R 1258→697→98, L 1452→817→121px; eye/head strict0 at all5 states.',font=font(18,True),fill='#244f43')
 d.text((left,tb+cnt*(ch+lab)+38),'4/7 numeric gates; 4 flipped skin facets, 1 head self pair, 8 new hair pairs at strong. No full production blink.',font=font(17),fill='#8b382a')
 board.save(D/path,quality=93)
make('actual-independent-eye-sequence.jpg',True);make('actual-independent-head-sequence.jpg',False)
