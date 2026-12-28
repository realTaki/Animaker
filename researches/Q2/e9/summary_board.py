"""Compact actual-results-only board from frozen scientific comparison screenshots."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
R=Path(__file__).resolve().parent
s=Image.open(R/'ai-stage/results/actual-ai-normal-stage.jpg').convert('RGB')
m=Image.open(R/'ai-multiview/results/actual-ai-multiview-normal-comparison.jpg').convert('RGB')
one=json.loads((R/'ai-stage/results/result.json').read_text());three=json.loads((R/'ai-multiview/results/result.json').read_text())
W=1200;H=1320;im=Image.new('RGB',(W,H),(20,24,31));d=ImageDraw.Draw(im)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';b='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
F=lambda n:ImageFont.truetype(font,n);B=lambda n:ImageFont.truetype(b,n)
def text(x,y,s,n=16,fill=(232,237,244),bold=False):d.text((x,y),s,font=B(n) if bold else F(n),fill=fill)
text(22,15,'Q2/e9  |  AI normal maps improve visible depth',27,bold=True)
text(22,51,'Real HJT Lumine face • three actual ImageGen calls • exact camera & semantic masks',15,fill=(187,198,212))
# The generated maps shown here are actual model outputs, not source ground truth.
for i,ns in enumerate(three['normal_scores']):
    x=124+356*i
    text(x,80,f"View {ns['camera']['yaw_deg']:+g}° · angular MAE {ns['angular_mae_deg']:.1f}°",14,bold=True)
    x0=124+i*189
    for j,y0 in enumerate([80,274]):
        tile=m.crop((x0,y0,x0+184,y0+184)).resize((165,165),Image.Resampling.LANCZOS)
        im.paste(tile,(x+166*j,104))
text(22,150,'Source RGB',13);text(22,170,'+ AI normal',13)
# Five columns: true source, hull, true geometric normal, AI single-front, AI three-view.
labels=['Actual source','Silhouette hull','Oracle normals','AI: front only','AI: 3 views'];tile=205;start=145;col=210
for i,l in enumerate(labels):text(start+i*col,290,l,13,bold=True)
def stage2(k,j):# image tiles, exact fixed board row geometry
    x=12+j*235;y=378+k*260;return s.crop((x,y,x+230,y+227)).resize((tile,tile),Image.Resampling.LANCZOS)
def stage3(k,j):
    x=124+j*189;y=484+k*193;return m.crop((x,y,x+184,y+184)).resize((tile,tile),Image.Resampling.LANCZOS)
for k,label in enumerate(['Observed front','Held +22.5°','Held +15° / +20°']):
    y=312+k*218;text(14,y+85,label,12,bold=True)
    kk=[0,3,4][k]
    for j,crop in enumerate([stage3(kk,0),stage3(kk,1),stage3(kk,2),stage2(k,4),stage3(kk,3)]): im.paste(crop,(start+j*col,y))
# Compact quantitative summary with corresponding matched baselines and no unsupported geometry claims.
y=978;d.rounded_rectangle((22,y,1178,H-18),radius=15,fill=(32,39,50))
text(41,y+15,'Measured depth error (mm; smaller is better)',18,bold=True)
rows=[('Front-only, observed',one['train']['A-hull-front']['mae_mm'],one['train']['C-geom-split']['mae_mm'],one['train']['E-predicted-split']['mae_mm']),('Front-only, near held',one['near_equal_view_mean']['A-hull-front']['mae_mm'],one['near_equal_view_mean']['C-geom-split']['mae_mm'],one['near_equal_view_mean']['E-predicted-split']['mae_mm']),('3-view, observed',three['train_equal_view_mean']['A-hull-front']['mae_mm'],three['train_equal_view_mean']['C-geom-split']['mae_mm'],three['train_equal_view_mean']['E-predicted-split']['mae_mm']),('3-view, near held',three['held_near_equal_view_mean']['A-hull-front']['mae_mm'],three['held_near_equal_view_mean']['C-geom-split']['mae_mm'],three['held_near_equal_view_mean']['E-predicted-split']['mae_mm'])]
for i,(lab,h,o,a) in enumerate(rows):
    yy=y+64+i*43;text(44,yy,lab,15)
    for j,(v,c) in enumerate([(h,(205,126,109)),(o,(97,184,195)),(a,(114,195,145))]):
        x=330+j*266;d.rounded_rectangle((x,yy+2,x+160*v/22,yy+18),radius=5,fill=c);text(x+168,yy-1,f'{v:.2f}',15,bold=True)
for j,l in enumerate(['Hull','Oracle geometry','Generated normal']):text(330+j*266,y+42,l,13,bold=True)
text(44,y+242,'3-view held: −43.1% depth error vs silhouette; coverage 94.5% vs 97.0%; 10/10 fixed gates passed.',16,bold=True,fill=(169,236,188))
text(44,y+268,'Visible 2.5D point estimates only: layers remain misregistered, faces show seams; not a production mesh.',14,fill=(194,206,219))
text(44,y+290,'Prior source and held views are exposed; these are controlled experiments on one real character, not generalization.',13,fill=(194,206,219))
out=R/'results/combined-actual-normal-comparison.jpg';im.save(out,quality=91);print(out)
