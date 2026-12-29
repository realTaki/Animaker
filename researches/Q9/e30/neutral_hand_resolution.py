"""Scout only: ordinary actual original Siroino source neutral body images and physical gauge sections.
No target author preset rendered or fit.
"""
import numpy as np,sys,json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R))
from base.qa.render_views import Camera,raster,clay
D=Path(__file__).resolve().parent;S=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-source-private.npz')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P=a['P'];F=a['F'];assert P.shape==(8421,3)and F.shape==(16704,3)
C={'whole':([0,.589,.034],1.30),'close':([.480,1.015,.006],.30)}
ST=[.365,.395,.425,.445,.465,.485,.505,.525,.543,.555,.565,.575,.582];SLAB=.0015
def measure(rgb,cam):
    m=np.any(rgb<240,axis=2);H,W=m.shape;s=H/cam.span
    # x direction stays actual world x for yaw0/front and top. Image up is world Y or -Z.
    x=cam.target@cam.axes[0]+(np.arange(W)+.5-W/2)/s
    up=cam.target@cam.axes[1]
    out={}
    for q in ST:
        j=np.flatnonzero(abs(x-q)<=SLAB)
        z=[]
        for i in j:
            y=np.flatnonzero(m[:,i])
            if len(y):
                z.append([(up+(H/2-(y[-1]+1))/s)*1000,(up+(H/2-y[0])/s)*1000,len(y)/s*1000])
        out[str(q)]={'physicalSlabColumns':len(j),'actualVisibleColumns':len(z),'observedOuterLowHighTotalThicknessMM':np.median(z,axis=0).tolist()if z else None}
    return out
out={'sourceNativeArraySHA':sha(S),'originalCC0SourceFBXSHA':'73aa62ee0a8805cda3a1649ffffb4a4899412f4da60bd206787602c7c19af0b0','worldXStationsM':ST,'worldXHalfSlabM':SLAB,'originalNativeV':len(P),'originalNativeT':len(F),'neutralViews':{}}
ims=[]
for key,(t,span)in C.items():
    out['neutralViews'][key]={}
    for mode,pitch in [('front',0),('top',90)]:
        cam=Camera(t,span,0,pitch,(512,512));hit,bc,dep=raster(cam(P),F,cam.size,one_sided=False);rgb=clay(P,F,hit,cam)
        f=D/f'neutral-{key}-{mode}.png';Image.fromarray(rgb).save(f);z=measure(rgb,cam)
        m=np.any(rgb<240,axis=2);bgclip=bool(m[0].any()or m[-1].any()or m[:,0].any()or m[:,-1].any())
        out['neutralViews'][key][mode]={'camera':cam.describe(),'actualRGBSHA':sha(f),'neutralMetrics':z,'foregroundClip':bgclip,'actualKnownGaugePixelMM':1000*span/512}
        print(key,mode,'px/mm',512/span/1000,'all stations',[(k,v['physicalSlabColumns'],v['actualVisibleColumns'])for k,v in z.items()],'clip',bgclip)
        # Actual observed station annotation, cropped whole-body hand for display only, measurement unchanged.
        im=Image.fromarray(rgb);d=ImageDraw.Draw(im);fnt=ImageFont.load_default(size=10)
        for q,z0 in z.items():
            xx=cam.size[1]/2+(float(q)-cam.target[0])/span*512;arr=z0['observedOuterLowHighTotalThicknessMM']
            if arr is None:continue
            up=cam.target@cam.axes[1];lo,hi=arr[:2];yl=256-(lo*.001-up)*512/span;yh=256-(hi*.001-up)*512/span
            d.line((xx,yh,xx,yl),fill=(223,35,55),width=1)
        if key=='whole':
            x0=int(256+(.33-cam.target[0])*512/span);x1=int(256+(.615-cam.target[0])*512/span)+1
            # crop actual source image near positive hand using physical camera gauge, preserves pixel evidence but enlarge for reader.
            up=cam.target@cam.axes[1];center=([0,1.015,0] if pitch==0 else [0,0,.006]);coord=np.asarray(center)@cam.axes[1];yy=256-(coord-up)*512/span
            y0=max(0,int(yy-.12*512/span));y1=min(512,int(yy+.12*512/span))
            im=im.crop((x0,y0,x1,y1)).resize((470,410),Image.Resampling.NEAREST)
        else:
            im=im.resize((470,410))
        ims.append((key,mode,im))
b=Image.new('RGB',(970,900),(245,248,250));dr=ImageDraw.Draw(b);fon=ImageFont.load_default(size=20)
dr.text((10,10),'Actual neutral source projected hand-local sections; same world stations, actual resolution',font=fon,fill=(22,32,45))
for j,(key,mode,p)in enumerate(ims):
    x=12+(j%2)*480;y=52+(j//2)*425;dr.text((x,y),f'{key} {mode}' + (' cropped/upscaled only for display' if key=='whole'else' actual close capture'),font=ImageFont.load_default(size=14),fill=(20,38,50));b.paste(p,(x,y+21))
b.save(D/'actual-neutral-resolution-board.jpg',quality=90)
out['scope']='Actual original source neutral only. Ordinary source RGB section observations at genuinely different calibrated orthographic resolutions, same actual world stations; whole crop enlarged for display only. No author target view or fit.'
(D/'neutral-resolution-qualification.json').write_text(json.dumps(out,indent=2))
