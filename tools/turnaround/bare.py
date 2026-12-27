"""Compare the bare cranial/jaw silhouette independently of the hairstyle.
The input guide is optional inferred evidence, not anatomical ground truth.
Coordinates are aligned by one uniform crown-to-chin scale and upper-skull
centre. Never resize the eyes, ear or jaw separately to improve a match."""
from pathlib import Path
import json,argparse
import numpy as np
from scipy import ndimage as nd
from PIL import Image,ImageDraw
from report import crop,panel,font,ANGLES,W,H
from measure import comp,xyextent,spans

def bare(im):
 z=np.asarray(im.convert('RGB')).astype(int);r,g,b=z.transpose(2,0,1);Y,X=np.indices(r.shape)
 # The large, lit skin area is closed at the chin by the jawline. Pink neck
 # shading and black clothing don't count as skull. Probe draw/read visually
 # before adopting this palette detector for a new character.
 skin=(r>228)&(g>197)&(r>g+11)&(g>b+2)
 main=comp(skin,600)[0];_,c,_,j=xyextent(main);h=j-c
 row=int(c+.21*h);l,rr=spans(main,row);x=.5*(l+rr)
 points={'crown':[x,int(c)],'chin':[float(np.median(np.where(main[j])[0])),int(j)]}
 # A second mask includes the pink helix and shadowed nape. The lit cheek
 # alone can split off the ear (or merge with it) between views. Do NOT use
 # that connectivity accident as a cranial width measurement. Below the
 # ears the *external* silhouette includes any neck visible above the chin.
 whole=(r>g+8)&(g>b+1)&(r>144)&(Y>=c)&(Y<=j)
 whole=nd.binary_fill_holes(nd.binary_closing(whole,iterations=2))
 body=comp(whole,650)[0]
 for frag in comp(whole,20)[1:]:
  l,t,rr,bt=xyextent(frag)
  if t<c+.83*h and t>c+.30*h and abs(.5*(l+rr)-x)<.51*h:body|=frag
 whole=nd.binary_fill_holes(body)

 for ratio in [.12,.22,.32,.42,.50,.60,.70,.75,.80,.86,.91,.96]:
  y=round(c+ratio*h);mask=whole[y];xx=np.flatnonzero(mask)
  if len(xx):points['L'+str(ratio)]=[int(xx[0]),y];points['R'+str(ratio)]=[int(xx[-1]),y]
 ir=(b>122)&(g>77)&(b>r+41)&(g>r+10)&(Y>c+.41*h)&(Y<c+.73*h)
 lumps=comp(ir,4);lumps=[s for s in lumps if xyextent(s)[2]-xyextent(s)[0]<.18*h and xyextent(s)[3]-xyextent(s)[1]<.13*h]
 lumps=sorted(lumps[:2],key=lambda s:np.mean(np.where(s)[1]),reverse=True)
 for name,s in zip(['near','far'],lumps):yy,xx=np.where(s);points[name+'Iris']=[float(np.mean(xx)),float(np.mean(yy))]
 # Outer contour excludes false edges inside the forehead (eyes, brows).
 return points,whole

def register(im,p):return crop(im,p)
def traced(im,points):
 al=np.asarray(crop(Image.fromarray((im*255).astype('uint8')).convert('RGB'),points))[:,:,0]>150
 return al&~nd.binary_erosion(al,iterations=1)
def canon(p,xy):return (np.array(xy)-p['crown'])*(300/(p['chin'][1]-p['crown'][1]))+[170,12]

def plates(src,folder,cfg,out):
 out.mkdir(exist_ok=True,parents=True);r=Image.open(src);rows={};scores={}
 for j in range(2):
  board=Image.new('RGB',(4*W+80,2*H+64),(245,246,248));ink=Image.new('RGB',(4*W,52+H),(245,246,248));dw=ImageDraw.Draw(board);od=ImageDraw.Draw(ink);od.text((8,4),'BARE HEAD    Cyan: inferred drawing    Red: actual skin    /    same crown-to-chin scale',font=font(16),fill='#263447')
  for i,n in enumerate(ANGLES[j*4:j*4+4]):
   a=cfg['cameraYaw'][str(n)];t=panel(r,n);m=Image.open(folder/f'{a}.png');T,F=bare(t);M,G=bare(m);rows[str(n)]={'reference':T,'render':M,'cameraYaw':a};scores[n]={k:round(float(np.linalg.norm(canon(T,T[k])-canon(M,M[k]))),2) for k in T.keys()&M.keys()}
   xx=i*W;dw.text((xx+81,8),f'Guide {n}°   /   camera {a}°',font=font(16),fill='#27374a');board.paste(register(t,T),(xx+80,36));board.paste(register(m,M),(xx+80,H+42))
   aa=traced(F,T);bb=traced(G,M);grey=np.array(register(m,M).convert('L'))*.18+212;base=np.stack([grey,grey,grey],axis=-1).astype('uint8');base[aa]=[0,135,150];base[bb]=[208,48,72];base[aa&bb]=[84,47,97];ink.paste(Image.fromarray(base),(xx,50));od.text((xx+6,27),f'{n}°',font=font(14),fill='#27374a')
  dw.text((6,49),'Guide',font=font(15),fill='#27374a');dw.text((6,H+48),'Model',font=font(15),fill='#27374a');board.save(out/f'bare-{j+1}.jpg',quality=94);ink.save(out/f'outline-{j+1}.png')
 (out/'measurements.json').write_text(json.dumps(rows));(out/'error.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('guide',type=Path);p.add_argument('renders',type=Path);p.add_argument('config',type=Path);p.add_argument('out',type=Path);a=p.parse_args();plates(a.guide,a.renders,json.loads(a.config.read_text()),a.out)
