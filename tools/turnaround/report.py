"""Create an evaluation from photographed panels and real renders. Alignment is a
single crown-to-chin uniform scale and centre translation; no independent feature
registration, retouching or synthetic "after" pixels are used."""
import argparse,json,math
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from measure import ANGLES,panel
S=300;W=340;H=338;keys=['farIris','nearIris','mouth','nose','chin','earEdge']
def field(p):
 c=np.array(p['crown']);return lambda v: (np.array(v)-c)*S/(p['chin'][1]-c[1])+[W/2,12]
def crop(im,p):
 c=p['crown'];k=(p['chin'][1]-c[1])/S
 return im.convert('RGB').transform((W,H),Image.Transform.AFFINE,(k,0,c[0]-k*W/2,0,k,c[1]-k*12),resample=Image.Resampling.BICUBIC,fillcolor=im.convert('RGB').getpixel((2,2)))
def load(p):return json.loads(Path(p).read_text())
def font(n): return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',n)
def groups(p):
 return {'jaw':[[f'jaw{s}{i}' for i in range(8)] for s in ['L','R']], 'near eye':[['nearApertureL','nearApertureTop','nearApertureR','nearApertureLow','nearApertureL']], 'face':[['mouth'],['nose'],['chin']],'bangs':[['fringe']],'axis':[['h10l','h20l','h35l','h50l'],['h10r','h20r','h35r','h50r']]}
def outline(d,ofs,p,color):
 f=field(p)
 for lines in groups(p).values():
  for ks in lines:
   pts=[tuple(f(p[k])+ofs) for k in ks if k in p]
   if len(pts)>1:d.line(pts,fill=color,width=2)
   for x,y in pts:d.ellipse((x-1.7,y-1.7,x+1.7,y+1.7),fill=color)
def metrics(A,B):
 def cat(k):
  if k.startswith('jaw'):return 'jaw'
  if k.startswith('nearAperture'):return 'near-aperture'
  if k in ('nearIris','farIris'):return 'iris-centers'
  if k in ('mouth','nose','chin'):return 'features'
  if k.startswith('h') and k[1:3] in ['10','20','35','50']:return 'crown-hair'
  if k in ('earIn','earEdge'):return 'ear'
  if k.startswith('hairline'):return 'bangs'
  if k.startswith('out'):return 'outer-silhouette'
 out={};f=field(A);g=field(B)
 for k in sorted(set(A)&set(B)):
  if cat(k):out.setdefault(cat(k),[]).append(float(np.linalg.norm(f(A[k])-g(B[k]))))
 return {k:round(math.sqrt(np.mean(np.square(v))),2) for k,v in out.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('reference',type=Path);p.add_argument('observations',type=Path);p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('out',type=Path);p.add_argument('--cameras',type=Path);a=p.parse_args();cameras=load(a.cameras)['cameraYaw'] if a.cameras else {};a.out.mkdir(parents=True,exist_ok=True)
 R=load(a.observations);O=load(str(a.old)+'.json');N=load(str(a.new)+'.json');ref=Image.open(a.reference);scores={}
 for group,angles in enumerate([ANGLES[:4],ANGLES[4:]]):
  canv=Image.new('RGB',(W*4+96,92+(H+8)*3),(249,247,243));d=ImageDraw.Draw(canv);d.text((16,12),'PILOT   /   Measured head turn',fill='#263447',font=font(26));d.text((525,20),'Guide drawing  /  previous model  /  fitted model',fill='#364558',font=font(16))
  ov=Image.new('RGB',(W*4,65+H),(245,246,247));dr=ImageDraw.Draw(ov);dr.text((10,4),'Contour check: cyan = guide, red = rendered   |   crown/chin scale only',fill='#243447',font=font(18))
  for row,name in enumerate(['Guide','Before','After']):d.text((11,95+row*(H+8)),name,fill='#27374a',font=font(18))
  for i,t in enumerate(angles):
   st=str(t);camera=cameras.get(st,t); xx=W*i+96
   info=(f'{t}°' if camera==t else f'Guide {t}° / camera {camera}°')+('   held out' if t in [52,75] else '');d.text((xx+8,65),info,font=font(17),fill='#324157');dr.text((i*W+10,38),info,fill='#334456',font=font(15))
   ims=[panel(ref,t),Image.open(a.old/f'{camera}.png'),Image.open(a.new/f'{camera}.png')];obs=[R[st],O[str(camera)],N[str(camera)]];imgs=[crop(m,q) for m,q in zip(ims,obs)]
   for r,v in enumerate(imgs):canv.paste(v,(xx,92+r*(H+8)))
   ov.paste(Image.blend(imgs[-1].convert('L').convert('RGB'),Image.new('RGB',(W,H),'white'),.58),(i*W,65));outline(dr,[i*W,65],R[st],'#008ca2');outline(dr,[i*W,65],N[str(camera)],'#e74c36')
   scores[st]={'old':metrics(R[st],O[str(camera)]),'new':metrics(R[st],N[str(camera)]),'farIris':[('farIris' in p) for p in obs]}
  canv.save(a.out/f'compare-{group}.jpg',quality=90);ov.save(a.out/f'overlay-{group}.png')
 (a.out/'scores.json').write_text(json.dumps(scores,indent=2)+'\n')
 for k,v in scores.items():print(k,v)
