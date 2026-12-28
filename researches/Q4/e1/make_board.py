from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from capture import CAMERAS,WEIGHTS
from evaluate import read_glb
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser()
 for k in ('legacy-fit','r194','held','result','out'):p.add_argument('--'+k,required=True,type=Path)
 a=p.parse_args();out=a.out;d=json.loads(a.result.read_text());held=json.loads((a.held/'receipt.json').read_text())
 assert len(held['views'])==96
 for r in held['views']:assert sha(a.held/r['png'])==r['sha']
 m,_=read_glb(a.r194,'R194');P=m['P'][m['rings'][4]].mean(0)-np.array([0,1.480,.071])
 arms=['R192','R193','R194','R194_oldD']; labels=['R192 · detached pen','R193 · uncoupled target','R194 · coupled target','R194 + old delta']
 W,H=1900,1280;im=Image.new('RGB',(W,H),'#f7f8fb');dr=ImageDraw.Draw(im)
 def font(n,b=False):
  try:return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',n)
  except:return ImageFont.load_default(size=n)
 title=font(38,True);head=font(23,True);small=font(19);tiny=font(17);body=font(20)
 def text(x,y,s,f=body,c='#263849'):dr.text((x,y),s,font=f,fill=c)
 text(28,18,'Pilot oral motion: a rest-pose pass can miss a moving defect',title)
 text(28,72,'Actual historical GLBs • fixed semantic head indices • 17 new interior weights + rest/full anchors',head)
 # Original author neutral reference only. Historical exact stock mouth closeups.
 src=a.legacy_fit/'r194-primary-mouth.jpg';assert sha(src)=='4364ca386c685848be7437e154e2ee84ce8d9c6af8ed6ece91f50e59a573e016'
 src0=Image.open(src).convert('RGB').crop((0,0,399,44))
 im.paste(src0.resize((420,47)),(28,145))
 text(28,113,'Original neutral design: 0°, 26°, 90°',small)
 text(28,197,'No reference for open expression',small)
 stock_inputs=[]
 for j,arm in enumerate(arms[:3]):
  x=486+j*460;text(x,112,arm+' · archived stock GLB view',head)
  for k,w in enumerate([0,1]):
   path=a.legacy_fit/f'{arm.lower()}-mouth-stock'/f'0-{w}-visible.png'
   stock_inputs.append({'arm':arm,'weight':w,'source':path.name,'sha':sha(path)})
   tile=Image.open(path).convert('RGB').crop((170,334,310,429)).resize((207,140))
   im.paste(tile,(x+k*211,154));text(x+6+k*211,292,f'weight {w}',tiny)
 # same held cameras at all three weights; mouth center from R194 rest, fixed common across arms
 text(28,340,'New held views · actual triangle depth raster (vertex tint only; texture, rig and optics omitted)',head)
 for vi,(yaw,pitch,L) in enumerate(CAMERAS):
  x=264+vi*403;text(x+5,375,f'Yaw {yaw:+}°, pitch {pitch:+}°',head)
  ya,pi=np.deg2rad([yaw,pitch]);eye=np.array([np.sin(ya)*np.cos(pi),np.sin(pi),np.cos(ya)*np.cos(pi)])
  rt=np.cross([0,1,0],eye);rt/=np.linalg.norm(rt);up=np.cross(eye,rt)
  cx=round(200+400/.17*(P@rt));cy=round(200-400/.17*(P@up))
  for wi,w in enumerate(WEIGHTS):
   text(x+wi*130+7,402,f'w={w:.2f}',tiny)
  for ri,arm in enumerate(arms):
   y=428+ri*119
   if vi==0:
    text(28,y+12,labels[ri],tiny);k=d['arms'][arm]
    text(28,y+42,f"self max {k['max_strict_head']} / pen {k['max_strict_pen_head']}",tiny,'#a53232' if k['max_strict_head'] or k['max_strict_pen_head'] else '#17684f')
   for wi,w in enumerate(WEIGHTS):
    file=a.held/f'{arm}-v{vi}-w{wi}-tint.png'
    tile=Image.open(file).crop((cx-66,cy-49,cx+66,cy+52)).resize((129,100))
    im.paste(tile,(x+wi*130,y))
 # Simple common-axis plots for actual geometry
 cols={'R192':'#a76b19','R193':'#a83d48','R194':'#18765b','R194_oldD':'#7256a8'}
 text(28,916,'Physical evidence: strict head self-intersections vs lip opening',head)
 def plot(x,y,w,h,key,maxy,yticks,tt):
  text(x,y-37,tt,small)
  l=x+55;r=x+w-20;t=y;b=y+h-36
  for v in yticks:
   yy=b-(b-t)*v/maxy;dr.line((l,yy,r,yy),fill='#dbe0e8',width=1);text(x,yy-9,f'{v:g}',tiny)
  for v in (0,.25,.5,.75,1):
   xx=l+(r-l)*v;dr.line((xx,t,xx,b),fill='#e7e9ee',width=1);text(xx-12,b+7,f'{v:g}',tiny)
  dr.line((l,b,r,b),fill='#344452',width=2)
  for arm in arms:
   rows=d['arms'][arm]['rows'];q=[(l+(r-l)*z['w'],b-(b-t)*z[key]/maxy) for z in rows]
   dr.line(q,fill=cols[arm],width=3)
   for xx,yy in q:dr.ellipse((xx-2,yy-2,xx+2,yy+2),fill=cols[arm])
 plot(28,985,900,220,'strict_head',32,[0,10,20,30],'Head self crossings (R192 pen contacts = 130, all samples)')
 plot(965,985,905,220,'ring4_projected_mm2',75,[0,25,50,75],'Projected aperture area (mm²)')
 for i,arm in enumerate(arms):text(30+470*i,1210,labels[i],small,cols[arm])
 text(28,1246,'R194 old delta is the exact R193 POSITION target on the unchanged R194 rest cage. Single-role, local bind-space evidence only.',tiny)
 im.save(out,quality=91,optimize=True)
 out.with_suffix('.provenance.json').write_text(json.dumps({'held_receipt_sha256':sha(a.held/'receipt.json'),'result_sha256':sha(a.result),'legacy_author_neutral_board_sha256':sha(src),'legacy_stock_input_crops':stock_inputs,'board_sha256':sha(out),'scope':'Source neutral artwork crop, exact frozen historical stock captures, new head-only actual triangle depth visualization and actual numerical results. No reference expression or full rig claim.'},indent=2))
if __name__=='__main__':main()
