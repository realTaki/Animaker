"""Match the historical bust only, using native old crown y=1 and fixed H=.273m.
No per-camera alignment, no full old fabricated."""
from pathlib import Path
import sys,json,hashlib,numpy as np
from PIL import Image
R,D=map(Path,sys.argv[1:3])
# Reuse actual rendering functions only, not its multi-view run.
src=(D/'render-board.py').read_text().split('# Full actual 5 source frames',1)[0]
exec(compile(src,'render-board.py:definitions','exec'),globals())
oldpath=R/'dist/manju/current/semantic-rig.glb'
newpath=D/'manju-rebuild.glb'
m=PosedGLB(oldpath);head=[p for p in m.parts() if p.name=='semantic_063_head/0'];assert len(head)==1
crown=float(head[0].points[:,1].max());assert abs(crown-1)<1e-6
H=.273; shift=(0,H*5.90-H*crown,0)
old=load(oldpath,scale=H,shift=shift);new=load(newpath)
img=Image.open(R/'tasks/manju/inputs/views/head-with-hair/generated-eight-view.png').convert('RGB');wi,he=img.size
shape=(440,350);target=[0,1.385,0];span=.72;rows=[[],[],[],[]];labels=[[] for _ in rows]
for idx in (0,1,2,4,6,7):
 yaw=idx*45
 s=img.crop((idx%4*wi//4,idx//4*he//2,(idx%4+1)*wi//4,(idx//4+1)*he//2)).resize(shape[::-1])
 aa=render(old,yaw,target,span,shape);bb=render(new,yaw,target,span,shape)
 for k,v in enumerate([np.array(s),aa['color'],bb['color'],bb['clay']]):
  rows[k].append(v);labels[k].append(f'{["Nominal reference","Prior bust same camera","New same camera","New true clay"][k]} {yaw} deg')
board(rows,labels,'matched-bust-source-old-new.jpg',6)
(D/'matched-bust-receipt.json').write_text(json.dumps({'priorSHA256':hashlib.sha256(oldpath.read_bytes()).hexdigest(),'newSHA256':hashlib.sha256(newpath.read_bytes()).hexdigest(),'priorScale':H,'priorTranslationM':shift,'priorCrownY':crown,'targetM':target,'spanM':span,'dimensionsHW':shape,'yawDegrees':[0,45,90,180,270,315],'scope':'same actual model camera, global crown/H match from old normalized semantic head crown; independent generated reference crop nominal in display; historical prior bust only; no full-role parity'},indent=2))
