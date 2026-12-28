"""Fixed same-camera semantic-budget comparison; uses frozen original and new actual captures."""
from pathlib import Path
import argparse,hashlib,json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import label,binary_fill_holes,binary_closing,binary_erosion,distance_transform_edt
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);a=p.parse_args()
D=Path(__file__).resolve().parents[1]; o=D/'output'; b=a.baseline/'output'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
source=a.repo/'tasks/willow/inputs/views/body/full-body-four-view.png'
ref=Image.open(source).convert('RGB').resize((1350,900),Image.Resampling.LANCZOS)
c=Image.open(b/'stock-final.png').convert('RGB');d=Image.open(o/'stock-budget.png').convert('RGB')
tw,th=240,400
assert c.width==d.width==4*tw and c.height>=8*th and d.height>=5*th
anchors=[(0,385,200,856,60),(385,710,520,859,61),(710,1005,843,855,60),(1005,1350,1153,855,60)]
yaws=[0,315,270,180];ground=th/2+.9*th/1.9;body_scale=th/1.9
def edge(m):return m&~binary_erosion(m)
def source_mask(a):
 a=np.asarray(a).astype(np.int16);bg=np.median(np.concatenate((a[:5].reshape(-1,3),a[-5:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3))),axis=0)
 m=np.max(np.abs(a-bg),axis=2)>24;m=binary_closing(m,iterations=2);ll,n=label(m);sizes=np.bincount(ll.ravel());sizes[0]=0;assert n>0
 return binary_fill_holes(ll==int(sizes.argmax()))
def model_mask(im):
 a=np.asarray(im).astype(np.int16);return binary_fill_holes(np.max(np.abs(a-a[-1,0]),axis=2)>8)
def score(m,q):
 e,f=edge(m),edge(q);assert e.any()and f.any()
 return {'IoU':float((m&q).sum()/(m|q).sum()),'symmetric_contour_px':float((distance_transform_edt(~f)[e].mean()+distance_transform_edt(~e)[f].mean())/2),'source_pixels':int(m.sum()),'model_pixels':int(q.sum())}
def tile(im,row,j):return im.crop((j*tw,row*th,(j+1)*tw,(row+1)*th))
sources=[];overlays=[];metrics=[];diffs=[]
prior=json.loads((b/'reference-metrics.json').read_text())
for j,(left,right,x,y,crown) in enumerate(anchors):
 img=ref.crop((left,0,right,900));m=source_mask(img);scl=1.70*body_scale/(y-crown)
 A=(1/scl,0,x-left-tw/2/scl,0,1/scl,y-ground/scl)
 aligned=img.transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.BICUBIC,fillcolor=(247,244,238))
 s=np.asarray(Image.fromarray(m.astype('u1')*255).transform((tw,th),Image.Transform.AFFINE,A,Image.Resampling.NEAREST))>0
 cm,dm=model_mask(tile(c,3,j)),model_mask(tile(d,1,j))
 r={'yaw':yaws[j],'C_source':score(s,cm),'D_source':score(s,dm),'D_vs_C':score(cm,dm)}
 assert r['C_source']==prior['fixed_nominal_camera_and_anchor_rows'][j]['new']
 r['D_vs_C_gate']=r['D_vs_C']['IoU']>=.98
 r['D_source_gate']=r['D_source']['IoU']>=r['C_source']['IoU']-.01
 metrics.append(r);sources.append(aligned)
 ov=(np.asarray(aligned)*.52+255*.48).astype('uint8')
 for mask,col in [(s,(220,52,63)),(cm,(225,156,30)),(dm,(0,145,186))]:ov[edge(mask)]=col
 overlays.append(Image.fromarray(ov))
 diff=np.full((th,tw,3),245,dtype='u1');diff[cm&dm]=[187,187,187];diff[cm&~dm]=[225,156,30];diff[dm&~cm]=[0,145,186]
 diffs.append(Image.fromarray(diff))
mean=lambda arm,key:float(np.mean([x[arm][key] for x in metrics]))
gates={'all_same_camera_IoU_ge_.98':all(x['D_vs_C_gate'] for x in metrics),'all_source_IoU_noninferior_within_.01':all(x['D_source_gate'] for x in metrics),'mean_same_camera_symmetric_contour_le_1.5px':mean('D_vs_C','symmetric_contour_px')<=1.5}
r={'source_sha256':sha(source),'baseline_capture_sha256':sha(b/'stock-final.png'),'candidate_capture_sha256':sha(o/'stock-budget.png'),'rows':metrics,'mean':{x:{k:mean(x,k) for k in ('IoU','symmetric_contour_px')} for x in ('C_source','D_source','D_vs_C')},'gates':gates,'scope':'Fixed historical source panel alignment and exact common model cameras. Silhouettes from filled rendered clay masks, not true 3D or independent blind data. No source or candidate registration changes.'}
(o/'budget-visual.json').write_text(json.dumps(r,indent=2)+'\n')
font=lambda n:ImageFont.load_default(size=n)
def makeboard(name,title,subtitle,rows,labels,shrink=1):
 header=77;dh=25;im=Image.new('RGB',(4*tw,header+len(rows)*(th+dh)),'#f7f4ee');dr=ImageDraw.Draw(im)
 dr.text((8,3),title,font=font(24),fill='#203240');dr.text((8,33),subtitle,font=font(15),fill='#203240')
 for j,y in enumerate(['front','oblique','profile','rear']):dr.text((j*tw+10,55),y,font=font(14),fill='#203240')
 for i,(row,lab) in enumerate(zip(rows,labels)):
  y=header+i*(th+dh);dr.text((8,y+4),lab,font=font(15),fill='#203240')
  for j,t in enumerate(row):im.paste(t,(j*tw,y+dh))
 if shrink!=1:im=im.resize((round(im.width*shrink),round(im.height*shrink)),Image.Resampling.LANCZOS)
 im.save(o/name,quality=88,subsampling=0)
cs=lambda n:[tile(c,n,j) for j in range(4)]
ds=lambda n:[tile(d,n,j) for j in range(4)]
makeboard('budget-comparison.jpg','Willow | semantic budget arm','43,754 -> 30,312 triangles | real source & same stock cameras | not final art',[sources,cs(1),ds(0),overlays,diffs],['Actual source (fixed registration)','C / original rebuild - 43,754T','D / one reduced sampling candidate - 30,312T','Contours: source red, C gold, D cyan','Actual silhouette difference: C-only gold, D-only cyan'],.75)
makeboard('budget-details.jpg','Willow | actual retained structure','Same source-derived head, skin and clips; new body/hair sample counts',[cs(3),ds(1),cs(5),ds(2),cs(6),ds(3),cs(7),ds(4)],['C / clay','D / clay','C / actual triangulated wire','D / actual triangulated wire','C / close head','D / close head','C / native clip 0,1,2,3s','D / native clip 0,1,2,3s'],.65)
print(json.dumps(r,indent=2))
