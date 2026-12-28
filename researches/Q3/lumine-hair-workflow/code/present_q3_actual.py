"""Post-freeze presentation only: actual ordinary matte renders + overlays.
Uses exact archived camera/mask/candidate receipts, asserts source masks and
previous score agreement. No fit or new camera measurements.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

p=argparse.ArgumentParser()
p.add_argument("--study-root",type=Path,required=True)
args=p.parse_args();root=args.study_root.resolve()
side=root/'hjt-side-lock-fit-v1';truth=root/'hjt-lumine-head-truth-v1'
sys.path.insert(0,str(side))
from fit_masks_only import model,I,raster
# Read renderer definitions only. Never rerun original exports.
file=truth/'render_hjt_head.py';ns={'__file__':str(file)}
exec(compile(file.read_text().split("contact('actual-isolation.jpg'",1)[0],str(file),'exec'),ns)
render=ns['render']
bg=np.array([23,27,33],dtype=np.uint8)
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
sm=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12)
header=68
def load(p):return json.loads(p.read_text())
def area(ref,m):
 return (ref&m).sum()/(ref|m).sum()
def overlay(m,g):
 a=np.zeros((*g.shape,3),np.uint8)+bg
 a[m&g]=[238,238,231];a[g&~m]=[58,202,219];a[m&~g]=[234,129,67]
 return Image.fromarray(a)
def cropbox(masks):
 u=np.logical_or.reduce(masks);yy,xx=np.nonzero(u);k=min(640,int(max(np.ptp(xx),np.ptp(yy))*1.08)+6)
 x0=int(np.clip((xx.min()+xx.max()-k)/2,0,640-k));y0=int(np.clip((yy.min()+yy.max()-k)/2,0,640-k))
 return x0,y0,x0+k,y0+k
def board(title,sub,views,mats,labels,tile=148,left=216):
 im=Image.new('RGB',(left+len(views)*tile,header+len(labels)*tile),tuple(bg));dr=ImageDraw.Draw(im)
 dr.text((8,4),title,font=font,fill='white')
 dr.text((8,24),sub,font=sm,fill=(185,205,219))
 for j,(y,e) in enumerate(views):
  dr.text((left+j*tile+5,48),f"{y:+g}°/{e:+g}°",font=sm,fill='white')
  rgb,g,cand=mats[j];box=cropbox([g,*cand])
  im.paste(rgb.crop(box).resize((tile,tile),Image.Resampling.LANCZOS),(left+j*tile,header))
  for i,m in enumerate(cand,1):
   im.paste(overlay(m,g).crop(box).resize((tile,tile),Image.Resampling.NEAREST),(left+j*tile,header+i*tile))
 for i,lb in enumerate(labels):dr.multiline_text((9,header+i*tile+tile//2-12),lb,font=sm,fill='white',spacing=4)
 return im
def combine(images,name):
 im=Image.new('RGB',(max(x.width for x in images),sum(x.height+8 for x in images)),tuple(bg))
 y=0
 for p in images:im.paste(p,(0,y));y+=p.height+8
 im.save(name,quality=92,optimize=True)
result=load(side/'row-refinement/new-held-result.json')
frozen=load(side/'row-refinement/frozen-row-controls.json');v1=load(side/'frozen-mask-only-controls.json')
data=load(side/'data-receipt-private.json');cams=load(side/'row-refinement/new_held_eval_only/camera-receipt.json')
target=np.array(data['camera_target']);scale=data['pixel_scale_px_per_m']
boards=[]
for ii,item in enumerate(frozen['runs']):
 name=item['part'];rec=data['locks'][name];H=rec['height'];c=np.array(rec['center'])
 controls=[('init cardinal-mask',item['initial'])]+[(r['arm'],r['controls'])for r in v1['runs']if r['part']==name]+[('row-fit selected',item['selected'])]
 metrics=[r for r in result['runs']if r['part']==name]
 labels=['Actual source render\n(single-sided matte)']+[f"{r['arm'].replace('_',' ')}\nIoU {r['held_mean_IoU']:.3f} | 3D {r['chamfer_RMSE_norm']:.4f} H"for r in metrics]
 mats=[];views=[]
 for k,r in enumerate(cams[name]):
  y,e=r['yaw_deg'],r['elevation_deg'];rgb,z,_,_,_=render([7+ii],y,e);g=np.isfinite(z)
  arch=np.load(side/'row-refinement/new_held_eval_only'/name/r['file'])
  assert np.array_equal(g,arch['mask'])
  ms=[]
  for k1,(_,q) in enumerate(controls):
   P=model(np.asarray(q),False)*H+c;R=np.array(r['view_rotation_R']);m=np.isfinite(raster(P-target,I,R,640,scale))
   assert abs(area(g,m)-metrics[k1]['held_IoU'][k])<1e-12
   ms.append(m)
  mats.append((rgb,g,ms));views.append((y,e))
 boards.append(board(f"Lumine actual side lock {ii+1} | source {metrics[0]['source_triangles']} T", "Sealed held 8, same 385V/756T candidates · white overlap / cyan missing / orange excess",views,mats,labels))
# Keep actual fork failure in same canonical study board; identical retrospective held cameras.
fork=load(side/'fork-fit-v1/retrospective-held8-result.json')
part=fork['parts'][0];pnames=[r['arm'] for r in part['runs']]
labels=['Actual source render']+[f"{r['arm']} | {r['T']}T\nIoU {r['held_mean_IoU']:.3f} | tail {r['held_tail_IoU']:.3f}"for r in part['runs']]
mats=[];views=[]
for k,r in enumerate(cams['side_lock_1']):
 y,e=r['yaw_deg'],r['elevation_deg'];rgb,z,_,_,_=render([7],y,e);g=np.isfinite(z);R=np.array(r['view_rotation_R'])
 ms=[]
 for a in part['runs']:
  c=np.load(side/'fork-fit-v1/candidate_only'/f"side_lock_1-{a['arm']}.npz")
  m=np.isfinite(raster(c['P']-target,c['I'],R,640,scale))
  assert abs(area(g,m)-a['per_view'][k]['iou'])<1e-12
  ms.append(m)
 mats.append((rgb,g,ms));views.append((y,e))
boards.append(board('Retrospective branch test | reject branch topology','Same held8 exposed in prior study; no new optimization. Branch fails validation/topology gate.',views,mats,labels))
combine(boards,side/'q3-e1-actual-comparison.jpg')
# Actual cap source: render existing exact isolator, no new pose or fit.
caproot=truth/'cap-inverse-disk-v1';file=truth/'isolated_cap_fringe_private.py';ns2={'__file__':str(file)}
exec(compile(file.read_text().split('from scipy.ndimage import label,binary_fill_holes',1)[0],str(file),'exec'),ns2)
caprender=ns2['render'];sourceids=ns2['cap'];capres=load(caproot/'held11-result.json')
capcams=load(caproot/'held_cap_eval_only/receipt.json')
labels=['Actual source render\n(one open cap)']+[f"{r['arm']} | 865V/1680T\nIoU {r['held_mean_IoU']:.3f} | 3D {r['normalized_sym_RMS']:.4f}H"for r in capres['results']]
mats=[];views=[]
for k,r in enumerate(capcams):
 y,e=r['yaw_deg'],r['elevation_deg'];rgb,z,tid,g,cc=caprender(sourceids,y,e)
 arch=np.load(caproot/'held_cap_eval_only'/r['file']);assert np.array_equal(g,arch['mask'])
 R=np.array(r['view_rotation_R']);ms=[]
 for a in capres['results']:
  c=np.load(caproot/'candidate_only'/f"{a['arm']}.npz");P=c['P'];ix=c['I'];tt=P[ix];fn=np.cross(tt[:,1]-tt[:,0],tt[:,2]-tt[:,0])
  m=np.isfinite(raster(P-ns2['target'],ix[fn@R[2]>0],R,640,ns2['scale']))
  assert abs(area(g,m)-a['per_view'][k]['IoU'])<1e-12
  ms.append(m)
 mats.append((rgb,g,ms));views.append((y,e))
b=board('Lumine actual cap/fringe | 1702 source triangles','Actual 11 held views; equal controls/1680T. Both fill almost all meaningful opening; variable rejected.',views,mats,labels,tile=114,left=216)
b.save(caproot/'q3-e2-actual-comparison.jpg',quality=92,optimize=True)
print('Boards written with exact archived masks and held IoU checks.')
