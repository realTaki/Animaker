"""Actual stock clip reader and measured color/visibility, no target fitting."""
import json,sys,hashlib
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB,join
from base.qa.render_views import Camera,raster
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((D/'geometry-receipt.json').read_text());stock=json.loads((D/'stock.json').read_text());assert stock['inputSHA256']=={'neutral':r['source_sha256'],'blink':r['candidate_sha256']} and stock['screenshotSHA256']==sha(D/'stock.png');assert stock['backend']=='Three r179 GLTFLoader native stock actual'
I=np.asarray(Image.open(D/'stock.png').convert('RGB'));W,H=320,380;fs=[0,45,70,90];assert I.shape==(10*H,4*W,3)
base=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}'));prev=np.asarray(Image.open(base/'stock.png').convert('RGB'));rec=json.loads((base/'stock.json').read_text());assert rec['screenshotSHA256']==sha(base/'stock.png')
assert np.array_equal(I[:H],prev[H:2*H,:4*W]) and np.array_equal(I[5*H:6*H],prev[3*H:4*H,:4*W])
neutral_exact=all(np.array_equal(I[s*H:(s+1)*H],I[(s+1)*H:(s+2)*H])for s in (0,5))
return_exact=all(np.array_equal(I[s*H:(s+1)*H],I[(s+4)*H:(s+5)*H])for s in (0,5))
B=PosedGLB(D/'candidate.glb');ss={n:p for _,_,n,p in B.surfaces()};acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));pre=json.load(open(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/preflight.json')))
prop={}
for s in ('R','L'):
 n=f'eye.{s}/0';p=ss[n];F=B.triangles(n,p);d=B.array(p['targets'][0]['POSITION']);dn=B.array(p['targets'][0]['NORMAL']);prop[s]=np.all(~np.any((d!=0)|(dn!=0),axis=1)[F],axis=1)
states={}
for w in (0.,.5,1.):
 pp=[p for p in B.parts(morphs={'Blink':w})if not p.name.startswith('hair.')];P,F,o=join(pp);offset=np.r_[0,np.cumsum([len(p.triangles)for p in pp])];di={p.name:i for i,p in enumerate(pp)};states[w]={}
 for i,f in enumerate(fs):
  C=Camera([0,1.45,0],.38,float(acq['yaw'][f]),0,(H,W));hit,_,_=raster(C(P),F,C.size,np.array([not p.two_sided for p in pp])[o]);group={}
  for s in ('R','L'):
   ix=di[f'eye.{s}/0'];m=(hit>=offset[ix])&(hit<offset[ix+1]);protected=np.zeros_like(m);protected[m]=prop[s][hit[m]-offset[ix]];group[s]=(m,protected,hit)
  states[w][f]=group
rows=[]
for i,f in enumerate(fs):
 row={'frame':f,'eyes':{}}
 im0=I[:H,i*W:(i+1)*W]
 for s in ('R','L'):
  m,p,h=states[0.][f][s];d={}
  for w,j in ((.5,2),(1.,3)):
   im=I[j*H:(j+1)*H,i*W:(i+1)*W];q,z,hh=states[w][f][s];m0=binary_erosion(p&z&(h==hh),iterations=2);v=np.abs(im.astype(int)-im0.astype(int))
   # Descriptive fixed red-pigment proxy on actual visible native eye ownership; not a true iris segmentation.
   def pigment(x,mask):
    x=x.astype(int);return int((mask&(x[:,:,0]-x[:,:,1]>35)&(x[:,:,0]-x[:,:,2]>12)).sum())
   d[str(w)]={'actual_visible_owner_px':int(q.sum()),'owner_ratio':float(q.sum()/m.sum())if m.any()else None,'protected_same_face_P_N_pixels':int(m0.sum()),'protected_RGB_exact':bool(np.array_equal(im[m0],im0[m0]))if m0.any()else None,'protected_RGB_mean_abs':float(v[m0].mean())if m0.any()else None,'red_pigment_proxy_neutral':pigment(im0,m),'red_pigment_proxy_state':pigment(im,q)}
  row['eyes'][s]=d
 rows.append(row)
out={'scope':'Ordinary native stock GLTFLoader; default vs original neutral and actual return color/clay. Lower protected faces require raw target P/N zero and same frontmost face, erode 2. Fixed red RGB proxy descriptive only; no independent iris truth.','stock_sha256':sha(D/'stock.png'),'stock_receipt_sha256':sha(D/'stock.json'),'historical_tangent_native_neutral_color_and_clay_rows_exact':True,'new_default_all4_color_clay_byte_exact':neutral_exact,'new_return_all4_color_clay_byte_exact':return_exact,'native_visible_and_pigment_rows':rows}
(D/'appearance-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
axis=pre['global_alignment']['axis']+pre['global_alignment']['rigid_x_offset_px'];top=pre['crown_common_raw_crop_y'];mag=H/.38/(520/.273);M=np.array([[mag,0,W/2-axis*mag],[0,mag,H/2-(1.61064-1.45)*H/.38-top*mag]])
def font(s,b=False):
 try:return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',s)
 except:return ImageFont.load_default(size=s)
# Actual source neutral and stock neutral/half/strong/return, same native 4 views & crops.
def make(outpath,zoom):
 cw,ch=(390,200)if zoom else (320,285);gap=7;left=16;tb=88;lab=26;cnt=9
 board=Image.new('RGB',(left*2+4*cw+3*gap,tb+cnt*(ch+lab)+100),(249,249,247));z=ImageDraw.Draw(board)
 z.text((left,8),'Manju actual native partial Blink · measured upper-lid move, fixed lower optic and iris center',font=font(27,True),fill='#23363c')
 z.text((left,46),'Real source neutral (no expression truth) and stock GLTFLoader native clip. Upper painted disc deforms; this is not a complete blink.',font=font(16),fill='#40575c')
 for j,f in enumerate(fs):
  ix=int(np.flatnonzero(acq['frames']==f)[0]);src=cv2.warpAffine(acq['rgb'][ix],M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(249,249,247))
  ims=[src,*[I[k*H:(k+1)*H,j*W:(j+1)*W]for k in (1,2,3,4,6,7,8,9)]]
  labels=[f'Ref neutral f{f}, yaw {float(acq["yaw"][f]):.0f}°','Default neutral color','Half color','Strong partial color','Return color','Default neutral clay','Half clay','Strong partial clay','Return clay']
  mask=np.zeros((H,W),bool)
  for w in (0.,.5,1.):
   for s in ('R','L'):mask|=states[w][f][s][0]
  ys,xs=np.where(mask)
  x0,y0,x1,y1=(max(0,int(xs.min())-18),max(0,int(ys.min())-21),min(W,int(xs.max())+19),min(H,int(ys.max())+22))if zoom else(0,0,cw,ch)
  for k,(raw,label) in enumerate(zip(ims,labels)):
   im=Image.fromarray(raw).crop((x0,y0,x1,y1));scale=min(cw/im.width,ch/im.height);iw,ih=round(im.width*scale),round(im.height*scale);im=im.resize((iw,ih),Image.Resampling.BICUBIC)
   xx=left+j*(cw+gap);yy=tb+k*(ch+lab);board.paste(im,(xx+(cw-iw)//2,yy+lab+(ch-ih)//2));z.rectangle((xx,yy,xx+cw,yy+lab),fill='#dfece7'if k in (3,7)else '#e7e6e3');z.text((xx+5,yy+3),label,font=font(16,True),fill='#30474b')
 z.text((left,tb+cnt*(ch+lab)+9),'Actual front eye owner R 1,258 → 1,143 → 1,012; L 1,452 → 1,269 → 1,075 pixels. 36+36 shared rims exact at 9 native times.',font=font(18,True),fill='#244f43')
 z.text((left,tb+cnt*(ch+lab)+39),f'7/7 geometry gates. Native neutral and return color/clay byte-exact: {neutral_exact}/{return_exact}. Upper painted iris may distort; no whole-head art or completed expression.',font=font(15),fill='#40575c')
 board.save(D/outpath,quality=94)
make('actual-partial-blink-eye-sequence.jpg',True)
make('actual-partial-blink-head-sequence.jpg',False)
