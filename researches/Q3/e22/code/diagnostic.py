"""Training-only visualization of the already tested, rejected first zero-target trial. NO new proposal or held rendering."""
import os
from pathlib import Path
import sys,json,hashlib,ast
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_erosion
D=Path(__file__).parent;W=Path(os.environ['ANIMAKE_E21_WORK']).resolve(strict=True);R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay,visible_edges
# Definition only, no optimizer rerun.
s=ast.parse((D/'fit.py').read_text());need={'deform','metric'}
from scipy.ndimage import distance_transform_edt
exec(compile(ast.Module(body=[x for x in s.body if isinstance(x,ast.FunctionDef)and x.name in need],type_ignores=[]),'frozen_grid_diagnostic','exec'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 f=json.loads((D/'fit-receipt.json').read_text());z=json.loads((D/'candidate-freeze.json').read_text());assert z['abstained'] and sha(D/'fit-receipt.json')==z['fitReceiptSHA']
 trial=next(x for x in f['actualProposals']if x['targetTotal']==x['targetOffRoot']==0 and x['actualOtherContextNonincrease'])
 assert trial['alpha']==trial['beta']==.16 and not trial['qualifies']
 q=json.loads((D/'observations/observed-case.json').read_text())['observedControls'];p=np.load(W/'private-candidates/front-edge-1-B.npz');P,I=p['P'],p['I']
 S=np.asarray(q['stations'],float);S[:,3:]=np.maximum(S[:,3:],.00025);t=(S[:,1]-S[0,1])/(S[-1,1]-S[0,1]);tt=np.linspace(0,1,16);c=np.column_stack([np.interp(tt,t,S[:,j])for j in range(3)]);wx=np.interp(tt,t,S[:,3]);B=deform(P,c,wx,trial['alpha'],trial['beta']);assert np.array_equal(B[40:],P[40:])
 C=q['cameras'][0];cut=f['rootCutoffRowPx']
 font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,21);sm=ImageFont.truetype(font,13);U=235;board=Image.new('RGB',(4*U,(U+45)*4+65),'#eeeae2');draw=ImageDraw.Draw(board)
 draw.text((7,4),'Actual local root rail | first zero-contact trial (REJECTED)',font=F,fill='#25435a');draw.text((7,31),'Actual train views only. Black source / blue B / red rejected. No held/candidate export.',font=sm,fill='#25435a')
 for k,y in enumerate((0,90,45,-45)):
  a=W/'observations'/f'front-edge-1-y{y}' if y in (0,90)else D/'observations'/f'y{y:+03d}-source'
  srcmask=np.asarray(Image.open(str(a)+'-mask.png'))>0;src=Image.open(str(a)+'-clay.png').convert('RGB');cam=Camera(C['target_m'],C['picture_height_m'],y,0,(512,512))
  ims=[];masks=[]
  for v in (P,B):
   hit,_,d=raster(cam(v),I,cam.size,one_sided=False);masks.append(hit>=0);ims.append(Image.fromarray(clay(v,I,hit,cam)))
  exact=metric(srcmask,masks[1],cut);old=next(x for x in trial['views']if x['yaw']==y);assert all(abs(exact[a]-old[a])<1e-12 for a in ('wholeBoundaryPx','rootBoundaryPx','iou'))
  # Common crop based on union in the predeclared root region with a small margin, not separate recentering.
  m=(srcmask|masks[0]|masks[1])&(np.arange(512)[:,None]<=cut+12);yy,xx=np.nonzero(m);rect=(max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(512,int(xx.max())+9),min(512,int(yy.max())+9))
  if rect[2]-rect[0]<rect[3]-rect[1]:
   dd=(rect[3]-rect[1]-rect[2]+rect[0]+1)//2;rect=(max(0,rect[0]-dd),rect[1],min(512,rect[2]+dd),rect[3])
  qim=np.full((512,512,3),248,np.uint8)
  for mask,color in [(srcmask,(25,25,25)),(masks[0],(35,100,195)),(masks[1],(207,65,65))]:
   edge=mask&~binary_erosion(mask);qim[edge]=color
  r0=f['baselineViews'][k];texts=[f'{y:+}° source',f'B frozen | 36/11 cross',f'α=.16 β=.16 | 0/0 cross',f'Root contour Δ {old["rootBoundaryPx"]-r0["rootBoundaryPx"]:+.2f}px']
  for j,(im,label)in enumerate(zip([src,*ims,Image.fromarray(qim)],texts)):
   x=j*U;yy=65+k*(U+45);im=im.crop(rect);im.thumbnail((U,U));bg=Image.new('RGB',(U,U),'#f8f8f8');bg.paste(im,((U-im.width)//2,(U-im.height)//2));board.paste(bg,(x,yy));draw.text((x+4,yy+U+5),label,font=sm,fill='#25435a')
  draw.text((3*U+4,65+k*(U+45)+U+23),f'Whole contour Δ{old["wholeBoundaryPx"]-r0["wholeBoundaryPx"]:+.2f}px',font=sm,fill='#25435a')
 board.save(D/'actual-rejected-grid-root-diagnostic.jpg',quality=92)
 # Caption-only correction to earlier acquisition board, not model recapture.
 png=Image.open(D/'actual-new-oblique-evidence.jpg').convert('RGB');n=Image.new('RGB',(png.width,png.height+18),'#eeeae2');n.paste(png,(0,0));dr=ImageDraw.Draw(n)
 for j,l in enumerate(['+45° native source','+45° frozen B','−45° native source','−45° frozen B']):
  dr.rectangle((300*j,360,300*(j+1)-1,387),fill='#eeeae2');dr.text((300*j+4,363),l,font=sm,fill='#25435a')
 n.save(D/'actual-new-oblique-evidence.jpg',quality=92)
 res={'kind':'same actual stored rejected training trial visualization; no new candidate/selection, no target true native interior/held rendered','priorTrialParameters':[trial['alpha'],trial['beta']],'observedContourMetricsVerifiedExact':True,'actualFront6TotalOffRoot':[trial['targetTotal'],trial['targetOffRoot']],'actualDiagnosticFigureSHA':sha(D/'actual-rejected-grid-root-diagnostic.jpg'),'actualAcquisitionFigureSHA':sha(D/'actual-new-oblique-evidence.jpg'),'scope':'caption-only acquired figure corrected; raw actual source observations unchanged'}
 (D/'diagnostic-receipt.json').write_text(json.dumps(res,indent=2)+'\n')
