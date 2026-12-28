"""Post-result actual stock screenshot and original profile overlay comparison."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--generated-front',type=Path,required=True);p.add_argument('--generated-oblique',type=Path,required=True);a=p.parse_args()
stock=Image.open(R/'results/actual-stock.png').convert('RGB')
soft=Image.open(R/'results/actual-native-relief-comparison.jpg').convert('RGB')
q=json.load(open(R/'results/result.json'));rr=json.load(open(R/'private-frozen/freeze.json'))
W=1180;H=1215;im=Image.new('RGB',(W,H),(21,25,32));d=ImageDraw.Draw(im);fp='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf';bold='/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf'
def txt(x,y,l,n=15,b=False,c=(231,237,244)):d.text((x,y),l,font=ImageFont.truetype(bold if b else fp,n),fill=c)
txt(18,12,'Q2/e10 | Authored Manju cage + local normal relief',26,True)
txt(18,45,'Two actual generated maps • same original anterior topology and pigment • approximate fixed source cameras',15,c=(189,202,215))
for j,(frame,generated) in enumerate([(0,a.generated_front),(40,a.generated_oblique)]):
    x=155+j*390;txt(x,72,f"f{frame:03d}: source + actual AI normal",14,True)
    source=Image.open(R/'input'/f'source-f{frame:03d}-padded.png').convert('RGB');normal=Image.open(generated).convert('RGB')
    for k,img in enumerate([source,normal]):im.paste(img.resize((180,180),Image.Resampling.LANCZOS),(x+k*184,93))
    rec=rr['registration'][j]['alignment'];txt(x,277,f"IoU {rec['iou']:.3f} • valid {100*rec['valid_fraction']:.1f}%",13)
labels=['Actual source','Original color A','Two-view color C','Original clay A','Two-view clay C'];tilew=204;tileh=230;cw=208
for i,l in enumerate(labels):txt(130+i*cw,306,l,13,True)
def st(row,col):
    return stock.crop((310*col,360*row,310*(col+1),360*(row+1))).resize((tilew,tileh),Image.Resampling.LANCZOS)
def so(row,col):
    x=24+col*257;y=82+row*298;return soft.crop((x,y,x+250,y+290)).resize((tilew,tileh),Image.Resampling.LANCZOS)
for k,(frame,col,softrow)in enumerate([(0,0,0),(210,2,1),(86,3,2)]):
    y=328+k*238;txt(14,y+108,f'f{frame:03d}',13,True)
    src=Image.open(a.study/'source'/f'crop-f{frame:03d}.png').convert('RGB').resize((tilew,tileh),Image.Resampling.LANCZOS)
    if frame==86:src=so(softrow,0);aclay=so(softrow,1);cclay=so(softrow,3)
    else:aclay=st(3,col);cclay=st(5,col)
    for j,img in enumerate([src,st(0,col),st(2,col),aclay,cclay]):im.paste(img,(130+j*cw,y))
yy=1051;d.rounded_rectangle((18,yy,W-18,H-15),radius=10,fill=(34,43,54))
txt(30,yy+12,'Fixed held actual curves — lower is better',17,True)
for i,(k,r)in enumerate(q['results'].items()):
    txt(35,yy+40+i*23,f"{k:12s}  nose/lip profile {r['profile_mean_px']:.3f} px   •   mouth {r['held_mouth_mean_px']:.3f} px   •   all visible landmarks {r['held_landmark_mean_px']:.3f} px",15)
txt(30,yy+116,'REJECT 3/5: C profile error +34.1%; three newly steep turns; exact shared collar and optics retained, strict crossings 0.',15,True,c=(244,183,166))
out=R/'results/actual-manju-stock-relief-board.jpg';im.save(out,quality=92);print(out)
