"""Actual fixed-view comparison of G30/G42 with the same physical 00f8 head.
Uses existing source registrations and manually frozen regions. Real Gemini
source views are nominal, inconsistent camera/pose; these are observed
silhouette/location diagnostics, not ground-truth shape or a whole art pass.
"""
from pathlib import Path
import json,hashlib,numpy as np,cv2
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent/'dist';O=D.parent/'observations'
W,H=295,374;A=[0,45,90,180,-90,-45];HF=[239,299,319,379,419,439];BF=[479,539,559,599,659,679];IDs=['G30','G42'];head='00f8b9b026306a58c9213d785501ead85c908a7e5132d33970f71772aac71ed1';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
raw={i:np.asarray(Image.open(D/f'actual-{i}-current-crossings.png').convert('RGB'))for i in IDs}
for i in IDs:
 p=D/f'actual-{i}-current-crossings.png';s=(D/f'capture-{i}-current-crossings-receipt.log').read_text();assert all(x in s for x in [sha(p),head,sha(D/f'willow-segmented-{i}-fixed-pigment.glb')])
def warm(a):
 r,g,b=a.astype(float).transpose(2,0,1)
 return (r-b>14)&(r-g>3)&(r>135)&(g>110)
def fill_small(m):
 holes=ndimage.binary_fill_holes(m)&~m;l,n=ndimage.label(holes);cs=np.bincount(l.ravel());small=np.flatnonzero((cs>0)&(cs<=16));return m|np.isin(l,small[small!=0])
def crop(i,j,r):return raw[i][r*H:(r+1)*H,j*W:(j+1)*W]
def mask(i,j):return np.max(abs(crop(i,j,2).astype(int)-[210,210,208]),axis=2)>9
def feat(t,p,roi):
 t=t&roi;p=p&roi;a=(t&p).sum();u=(t|p).sum()
 return {'target_pixels':int(t.sum()),'predicted_pixels':int(p.sum()),'iou':float(a/max(1,u)),'recall':float(a/max(1,t.sum())),'extra_over_target':float((p&~t).sum()/max(1,t.sum())),'missing_pixels':int((t&~p).sum()),'extra_pixels':int((p&~t).sum())}
actual={i:json.load(open(D/f'geometry-audit-{i}.json'))['summary']for i in IDs}
ss=.002*H/.92;M=np.array([[ss,0,W/2-230*ss],[0,ss,H/2-(1.789-1.475)*H/.92-53*ss]],float)
src=np.asarray(Image.open(O/'body-f599-crop.png').convert('RGB'));m=ndimage.binary_closing(warm(src),iterations=2);l,n=ndimage.label(m);c=np.bincount(l.ravel());c[0]=0;m=fill_small(l==c.argmax())
warp=lambda m,aff:cv2.warpAffine(m.astype(np.uint8),aff,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
target=warp(m,M);Y,X=np.indices((H,W));sx=(X-M[0,2])/ss;sy=(Y-M[1,2])/ss
regions={'rear_full':np.ones_like(target,bool),'rear_lower':Y>=194,'rear_outer_R5_region':(sx>=310)&(sx<=388)&(sy>=295)&(sy<=395),'rear_central_R6_region':(sx>=198)&(sx<=263)&(sy>=285)&(sy<=419)}
# Report observed open spaces (gray/lavender in source) in the two source
# regions, including non-enclosed gap pixels. The full local comparison is
# primary; don't infer hair behind body/clothes.
rows={i:{}for i in IDs};over={}
for i in IDs:
 p=mask(i,3)
 for n,r in regions.items():rows[i][n]=feat(target,p,r)
 over[i]=crop(i,3,2).copy();over[i][target&~p]=[230,73,49];over[i][p&~target]=[60,150,246]
# Existing side-corridor source polygons and same no-guess nose projection.
side_obs={559:{'yaw':90,'nose':[155,166],'polygon':[[209,175],[300,150],[307,185],[319,216],[333,242],[346,272],[355,297],[358,324],[351,351],[339,377],[329,398],[314,419],[302,435],[296,432],[285,420],[282,400],[274,374],[266,366],[258,346],[261,324],[269,307],[270,287],[264,268],[253,248],[239,232],[224,219],[215,206],[212,190]]},659:{'yaw':-90,'nose':[286,158],'polygon':[[140,150],[137,175],[127,202],[112,231],[99,260],[92,290],[93,320],[99,348],[104,377],[116,403],[120,390],[134,372],[143,380],[156,376],[166,367],[171,344],[172,315],[177,283],[181,258],[190,230],[205,210],[213,187],[222,166]]}}
sc=H/.92
for f,r in side_obs.items():
 s=np.asarray(Image.open(O/f'body-f{f}-crop.png').convert('RGB'));poly=np.zeros(s.shape[:2],np.uint8);cv2.fillPoly(poly,[np.asarray(r['polygon'],np.int32)],1);m=fill_small(ndimage.binary_closing(warm(s)&(poly>0),iterations=2)&(poly>0))
 ang=np.deg2rad(r['yaw']);right=np.array([np.cos(ang),0,-np.sin(ang)]);p=np.asarray([0,1.56690598,.1333563]);pr=np.array([W/2+p@right*sc,H/2-(p[1]-1.475)*sc]);shift=pr-np.array(r['nose'])*ss;aff=np.array([[ss,0,shift[0]],[0,ss,shift[1]]]);tm=warp(m,aff);rgn=Y>=round(ss*175+shift[1])
 for i in IDs:rows[i][f'side_{f}']=feat(tm,mask(i,2 if r['yaw']>0 else 4),rgn)
# Current same head and hair unchanged upper; ordinary actual close color
# and opaque head exposure are directly compared at six nominal views.
dif={}
for j,yaw in enumerate(A):
 dif[str(yaw)]={'close_color_pixels_changed':int(np.any(crop('G30',j,0)!=crop('G42',j,0),2).sum()),'actual_opaque_head_exposure_pixels_G30':int((crop('G30',j,4)==[234,20,59]).all(2).sum()),'actual_opaque_head_exposure_pixels_G42':int((crop('G42',j,4)==[234,20,59]).all(2).sum())}
# Board: ordinary actual same-camera full hair geometry with source actual
# body crops and a high-resolution local paired boundary inset.
font=lambda n,b=False:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-'+('Bold'if b else'Regular')+'.ttf',n)
B=Image.new('RGB',(W*6,123+3*404+520),(31,37,49));d=ImageDraw.Draw(B)
d.text((12,8),'WILLOW | PAIRED SOURCE CURL EDGES AND INDEPENDENT OUTER RETURN',font=font(28,True),fill='white')
d.text((12,43),'Actual closed clumps 27 → 29, identical 18,216 triangles | strict self18→18, interclump88→88, current head0→0.',font=font(20),fill='#dde6ed')
d.text((12,73),'Same exact 00f8 head and stock WebGL camera; source views only nominal. Geometry/shape diagnostics, not complete art acceptance.',font=font(18),fill='#cdd9e4')
for j,(yaw,f)in enumerate(zip(A,BF)):
 x=j*W
 for k,label in enumerate(['SOURCE BODY','G30 FULL CLAY','G42 FULL CLAY']):
  y=123+k*404;d.text((x+6,y+5),f'{label} | {yaw:+}°'+(f' f{f}' if k==0 else ''),font=font(16,True),fill='white')
  if k==0:
   src=Image.open(O/f'body-f{f}-crop.png').convert('RGB');z=src.resize((round(src.width*ss),round(src.height*ss)));z1=Image.new('RGB',(W,H),(210,210,208));z1.paste(z,(round(M[0,2]),round(M[1,2])));B.paste(z1,(x,y+30))
  else:B.paste(Image.fromarray(crop(IDs[k-1],j,2)),(x,y+30))
# Source F599 actual paired rear overlay at native crop. Only altered lines,
# plus exact separate branch attachment. No raw game mesh or source assets.
q=json.load(open(D/'groom-G42-authoring.json'));p=Image.open(O/'body-f599-crop.png').convert('RGB')
p=p.crop((174,265,389,423)).resize((580,426));dr=ImageDraw.Draw(p)
colors={'R5':'#1978be','R5a':'#e05360','R6':'#20a46a','R4a':'#db8d22'}
for m in q['parts']:
 c=m['name'].split()[0]
 if c not in colors:continue
 rail=np.asarray(m.get('paired_terminal_rails_px',m.get('actual_paired_inner_rails_px')));rail=(rail-np.array([174,265]))*np.array([580/215,426/158])
 for k in range(2):dr.line([tuple(x)for x in rail[:,k]],fill=colors[c],width=3)
 dr.text(tuple(rail[-1,0]),c,font=font(19,True),fill=colors[c])
y=123+3*404+10;d.text((12,y),'SOURCE f599 | paired curves and two returns',font=font(18,True),fill='white');B.paste(p,(0,y+32))
# matched actual rear lower masks enlarged; source actual mask false missing
# and extra at original fixed framing; blue extra, red missing
for k,i in enumerate(IDs):
 x=590+k*590
 d.text((x+6,y),f'{i} rear lower | local outer IoU {rows[i]["rear_outer_R5_region"]["iou"]:.3f} | center {rows[i]["rear_central_R6_region"]["iou"]:.3f}',font=font(17,True),fill='white')
 a=Image.fromarray(over[i]).crop((76,194,280,352)).resize((580,426));B.paste(a,(x,y+32))
out=D/'G30-G42-source-curl-comparison.jpg';B.save(out,quality=94,optimize=True)
receipt={'comparison_board_sha256':sha(out),'current_head_sha256':head,'frozen_source_video_sha256':'e35a9852a5c5b38eead09fa7ada526218c4e12640d0c537bf45fe7d053aaa66b','camera':{'model_nominal_yaw':A,'close_height_m':.46,'close_target_y_m':1.612,'full_height_m':.92,'full_target_y_m':1.475,'actual_frame':{'head':HF,'body':BF}},'regions_px_source':{'rear_outer_R5':[310,295,388,395],'rear_central_R6':[198,285,263,419]},'source_sha':{str(f):sha(O/f'body-f{f}-crop.png')for f in BF},'capture_sha':{i:sha(D/f'actual-{i}-current-crossings.png')for i in IDs},'geometry':actual,'metrics':rows,'close_actual_pixels':dif,'limits':'Actual generated source f599 rear and side profiles used for guidance, not independent calibrated truth; lower local contour is a same-source fit measure. Near view and physical head are identical, candidate only changes lower two clumps/split. No body, rig or whole visual art pass.'}
(D/'G30-G42-source-curl-comparison-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
for i,r in rows.items():print(i,{k:{a:round(b,4)if isinstance(b,float)else b for a,b in m.items()}for k,m in r.items()})
print('board',sha(out),'close',dif)
