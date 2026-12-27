import argparse,json,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
parser=argparse.ArgumentParser();parser.add_argument('video',type=Path);parser.add_argument('calibration',type=Path);parser.add_argument('arc_report',type=Path);parser.add_argument('render',type=Path);a=parser.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/fitting'));from multiview import decode_local_video
out=a.render;C=json.loads(a.calibration.read_text());cfg=C['config'];D=json.loads(a.arc_report.read_text());F=decode_local_video(a.video,360,640)
s=460;H=cfg['head_height_px'];step=1.75*H/s;cx,cy=cfg['image_center'];cy+=.235*H;left=cx-.875*H;top=cy-.875*H
def raw(n):return Image.fromarray(F[n]).transform((s,s),Image.Transform.AFFINE,(step/2,0,left/2,0,step/2,top/2),Image.Resampling.BICUBIC,fillcolor=(237,232,226)).convert('RGB')
def skin(a):
 r,g,b=a.astype(int).transpose(2,0,1);return (r>150)&(g>90)&(r-g>12)&(r-b>19)
def green(a):
 r,g,b=a.astype(int).transpose(2,0,1);return (g>180)&(g-r>90)&(g-b>90)
kinds=['prior','tone0','tone1','tone2'];O=[];S={}
for v in D['observations']:
 n=v['frame'];R=np.array(raw(n)).astype(int);G=np.array(Image.open(out/f'mask-{n}.png').convert('RGB'));V=green(G)&skin(R);res={}
 for k in kinds:
  M=np.array(Image.open(out/f'{k}-{n}.png').convert('RGB')).astype(int)
  dif=np.abs(M[V]-R[V]);rd=R[:,:,1]<175;md=M[:,:,1]<175
  rr=rd[V];mm=md[V];union=np.logical_or(rr,mm).sum();intersection=np.logical_and(rr,mm).sum();
  res[k]={'mae_rgb':float(np.mean(dif)), 'shadow_iou':float(intersection/union) if union else None,'source_dark_ratio':float(rr.mean()),'actual_dark_ratio':float(mm.mean()),'median_model':np.median(M[V],axis=0).tolist(),'median_source':np.median(R[V],axis=0).tolist()}
 O.append({'frame':n,'split':v['split'],'pixels':int(V.sum()),'variants':res})
 assert V.sum()>50,n
for g in ['fit','holdout']:
 z=[q for q in O if q['split']==g];S[g]={k:{'mae_rgb':float(np.mean([q['variants'][k]['mae_rgb'] for q in z])),'shadow_iou':float(np.mean([q['variants'][k]['shadow_iou'] for q in z if q['variants'][k]['shadow_iou'] is not None])), 'source_dark_ratio':float(np.mean([q['variants'][k]['source_dark_ratio'] for q in z])), 'actual_dark_ratio':float(np.mean([q['variants'][k]['actual_dark_ratio'] for q in z]))} for k in kinds}
selected=min(kinds,key=lambda k:S['fit'][k]['mae_rgb']);report={'scope':'actual raw RGB at same fixed camera and common independently rendered anatomical neck support green mask, source visible skin only; source frame observations retained separately; variants chosen by fit RGB loss not held; imperfect correspondence not texture transfer','summary':S,'results':O,'fit_selected':selected}
(out/'neck-tone-report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['fit_selected','summary']},indent=2))
# Note crop is the same per image in this registered result.
names=['prior','tone0','tone1','tone2']
ids=[226,16,44,56,198,216];W=230;HH=177;sheet=Image.new('RGB',((W+7)*len(ids)+12,5*(HH+22)+69),'#f6f2ef');d=ImageDraw.Draw(sheet);font=lambda n:ImageFont.truetype('DejaVuSans.ttf',n);d.text((8,7),'Same true geometry / raw source and three fixed 3D light directions',font=font(20),fill='#292737');d.text((8,35),'No projected texture, no camera-conditioned shading. Material fit-only selection.',font=font(13),fill='#625b68')
xy=(round((170-left)/step),round((460-top)/step),round((550-left)/step),round((760-top)/step))
for i,n in enumerate(ids):
 x=8+i*(W+7);row=next(q for q in O if q['frame']==n);d.text((x,56),f"#{n} {row['split']}",font=font(13),fill='#625b68')
 images=[raw(n),*[Image.open(out/f'{k}-{n}.png').convert('RGB') for k in names]]
 for j,img in enumerate(images):
  y=78+j*(HH+22);sheet.paste(img.crop(xy).resize((W,HH),Image.Resampling.LANCZOS),(x,y));lab=['Raw source','R72 actual',*['candidate '+k[-1] for k in names[1:]]][j];d.text((x,y+HH+1),lab,font=font(12),fill='#625b68')
sheet.save(out/'all-tone-candidates.jpg',quality=94);sheet.thumbnail((750,555));sheet.save(out/'all-tone-candidates-small.jpg',quality=94)
W=275;HH=210;sheet=Image.new('RGB',((W+7)*len(ids)+12,3*(HH+27)+91),'#f6f2ef');d=ImageDraw.Draw(sheet);d.text((8,7),'Source / existing / selected fixed physical shadow tone',font=font(22),fill='#292737');d.text((8,35),'All neck/head geometry unchanged (actual receipt); no facial image projection',font=font(14),fill='#625b68')
for i,n in enumerate(ids):
 x=8+i*(W+7);row=next(q for q in O if q['frame']==n);d.text((x,57),f"#{n} {row['split']} {row['variants']['prior']['mae_rgb']:.1f}→{row['variants'][selected]['mae_rgb']:.1f} RGB",font=font(13),fill='#625b68')
 for j,img in enumerate([raw(n),Image.open(out/f'prior-{n}.png').convert('RGB'),Image.open(out/f'{selected}-{n}.png').convert('RGB')]):
  y=78+j*(HH+27);sheet.paste(img.crop(xy).resize((W,HH),Image.Resampling.LANCZOS),(x,y));d.text((x,y+HH+2),['source raw','R72 actual',f'actual {selected}'][j],font=font(13),fill='#625b68')
sheet.save(out/'selected-tone-comparison.jpg',quality=94);sheet.thumbnail((750,555));sheet.save(out/'selected-tone-comparison-small.jpg',quality=94)
