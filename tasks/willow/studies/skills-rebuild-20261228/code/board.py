"""Common fixed registration of primary four-view reference, source overlays, and stock native candidate views."""
from pathlib import Path
import argparse,json,hashlib,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_fill_holes,binary_closing,binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parents[1];p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);a=p.parse_args()
src=a.repo/'tasks/willow/inputs/views/body/full-body-four-view.png';ref=Image.open(src).convert('RGB').resize((1350,900),Image.Resampling.LANCZOS)
stock=Image.open(D/'output/stock-final.png').convert('RGB').crop((0,0,960,3200));tw,th=240,400
# Fixed human-read source anchors measured in the 1350x900 raster. No per-model fitting.
# Panel x intervals, anatomical stance midline/ankle line, ground soles, main skull hair crown.
anchors=[(0,385,200,856,60),(385,710,520,859,61),(710,1005,843,855,60),(1005,1350,1153,855,60)]
yaws=[0,315,270,180];ground=th/2+.9*th/1.9;body_scale=th/1.9;target_crown=1.70
font=lambda n:ImageFont.load_default(size=n)
sources=[];metrics=[];overlays=[];wire_over=[];masks=[]
def edge(m):return m&~binary_erosion(m)
def source_mask(a):
 # Largest connected outline and filled contour, with local paper estimate; actual source background is textured.
 a=np.asarray(a).astype(np.int16);bg=np.median(np.concatenate((a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3))),axis=0)
 m=np.max(np.abs(a-bg),axis=2)>24
 m=binary_closing(m,iterations=2);ll,n=label(m);sizes=np.bincount(ll.ravel());sizes[0]=0;assert n>0
 return binary_fill_holes(ll==int(sizes.argmax()))
def model_mask(im):
 a=np.asarray(im).astype(np.int16);bg=a[-1,0];m=np.max(np.abs(a-bg),axis=2)>8;return binary_fill_holes(m)
def score(m,q):
 e,f=edge(m),edge(q);assert e.any()and f.any()
 return {'IoU':float((m&q).sum()/(m|q).sum()),'symmetric_contour_px':float((distance_transform_edt(~f)[e].mean()+distance_transform_edt(~e)[f].mean())/2),'source_pixels':int(m.sum()),'model_pixels':int(q.sum())}
for j,(left,right,x,y,crown) in enumerate(anchors):
 image=ref.crop((left,0,right,900));m=source_mask(image)
 scale=target_crown*body_scale/(y-crown)
 # inverse affine canvas x/y -> source-panel pixels (same for both model arms)
 A=(1/scale,0,x-left-tw/2/scale,0,1/scale,y-ground/scale)
 aligned=image.transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.BICUBIC,fillcolor=(247,244,238));s=np.asarray(Image.fromarray(m.astype('u1')*255).transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.NEAREST))>0
 a0=stock.crop((j*tw,2*th,(j+1)*tw,3*th));a1=stock.crop((j*tw,3*th,(j+1)*tw,4*th));old,new=model_mask(a0),model_mask(a1)
 sources.append(aligned);masks.append(s);metrics.append({'yaw_nominal_degrees':yaws[j],'source_anchor_xy': [x,y],'source_crown_y':crown,'source_scale_px_per_input_px':scale,'old':score(s,old),'new':score(s,new)})
 ov=(np.asarray(aligned)*.52+np.array([255,255,255])*.48).astype('uint8')
 for m0,c0 in [(s,(220,52,63)),(old,(220,152,38)),(new,(0,145,186))]:ov[edge(m0)]=c0
 overlays.append(Image.fromarray(ov))
 wi=np.asarray(stock.crop((j*tw,5*th,(j+1)*tw,6*th))).astype(int)
 # Pick only actually drawn blue wire pixels in stock view (wire/clay same registered camera).
 w=(wi[:,:,2]-wi[:,:,0]>9)&(wi[:,:,1]-wi[:,:,0]>9)&(wi[:,:,0]<110)
 im=(np.asarray(aligned)*.72+255*.28).astype('uint8');im[w]=[32,103,159];wire_over.append(Image.fromarray(im))
def tile(row,j):return stock.crop((j*tw,row*th,(j+1)*tw,(row+1)*th))
labels=['Source: primary four-view sheet (fixed registration)','Old canonical model / ordinary colour','New model / ordinary colour','Old / clay','New / clay','Old / actual native wire','New / actual native wire','Source red / old gold / new cyan contours','Source + actual new native triangulated wire']
h=73+len(labels)*(th+24);out=Image.new('RGB',(4*tw,h),'#f7f4ee');dr=ImageDraw.Draw(out);dr.text((8,4),'Willow: actual independent reconstruction',font=font(24),fill='#203240');dr.text((8,32),'Source and same-camera stock GLTFLoader | 43,754 triangles | whole art remains WIP',font=font(15),fill='#203240')
for j,y in enumerate(yaws):dr.text((j*tw+10,54),['front 0°','oblique -45°','profile -90°','rear 180°'][j],font=font(14),fill='#203240')
rows=[sources]+[[tile(i,j)for j in range(4)]for i in range(6)]+[overlays,wire_over]
for i,(label0,tiles) in enumerate(zip(labels,rows)):
 y=73+i*(th+24);dr.text((8,y+4),label0,font=font(15),fill='#203240')
 for j,im in enumerate(tiles):out.paste(im,(j*tw,y+24))
out.save(D/'output/actual-reference-comparison.jpg',quality=88,subsampling=0)
# User-facing concise board: source + old/new colour + actual contour; clay/wire in full board.
labels=['Actual full-body source','Previous model - 326,632T','New independent model - 43,754T','Fixed source contour overlay']
im=Image.new('RGB',(4*tw,70+4*(th+24)),'#f7f4ee');dr=ImageDraw.Draw(im);dr.text((8,3),'Willow: new full-character reconstruction',font=font(24),fill='#203240');dr.text((8,31),'Comparative prototype, not finished art; source pose/cameras approximate.',font=font(15),fill='#203240')
for j,x in enumerate(['front','oblique','profile','rear']):dr.text((j*tw+10,51),x,font=font(14),fill='#203240')
for i,(lab,ts) in enumerate(zip(labels,[sources,rows[1],rows[2],overlays])):
 y=70+i*(th+24);dr.text((8,y+4),lab,font=font(15),fill='#203240')
 for j,v in enumerate(ts):im.paste(v,(j*tw,y+24))
im.save(D/'output/actual-user-board.jpg',quality=90,subsampling=0)
m={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'native_capture_sha256':hashlib.sha256((D/'output/stock-final.png').read_bytes()).hexdigest(),'fixed_nominal_camera_and_anchor_rows':metrics,'mean_old_IoU':float(np.mean([x['old']['IoU']for x in metrics])),'mean_new_IoU':float(np.mean([x['new']['IoU']for x in metrics])),'mean_old_contour_px':float(np.mean([x['old']['symmetric_contour_px']for x in metrics])),'mean_new_contour_px':float(np.mean([x['new']['symmetric_contour_px']for x in metrics])),'scope':'Descriptive full-body primary sheet. Similarity registration fixed per original source panel using stance/crown/ground, no per-arm optimization. Approximate yaw from visible drawing pose; source mask largest contour and fill, model mask colour difference in stock clay. Source and output styles differ; no independent 3D truth or blind validation.'}
(D/'output/reference-metrics.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps(m,indent=2))
