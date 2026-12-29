"""Source-assisted acquisition: two new actual isolated source RGB/masks and sanitized known host."""
import os
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;W=Path(os.environ['ANIMAKE_E21_WORK']).resolve(strict=True);R=Path(os.environ['ANIMAKE_REPO']).resolve(strict=True);sys.path.insert(0,str(R/'base/qa'))
from render_views import Camera,raster,clay
from strict_crossing_gate import cross_exact
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if __name__=='__main__':
 st=time.monotonic();name='front-edge-1';assert sha(W/'final-private-seal.sha256')=='cef5f780271b405365b64e034c78cd58a3b3d42cfc5bdc93f638dcbe8c83e2a5'
 f=json.loads((W/'fit-receipt.json').read_text())['arms'][name]['B'];p0=W/'private-candidates'/f'{name}-B.npz';assert sha(p0)==f['candidatePhysicalSHA']=='98c9af3d6d6c13c5d95b292dc6361d7e2e46b19bda743241d7bddf516ccd264a'
 q=next(x for x in json.loads((W/'observations/observed-controls.json').read_text())['locks']if x['name']==name)
 cc=json.loads((W/'qualification-receipt.json').read_text());ctx=W/'private-truth/context.npz';src=W/'private-truth'/f'{name}.npz'
 assert sha(ctx)==cc['sourceContextSHA'] and sha(src)==next(x['privateTruthSha']for x in cc['sourceLockTruth']if x['name']==name)
 z=np.load(ctx);P,I,L,H,HI,HL=[z[k]for k in ('P','I','labels','H','HI','hostTriangleObject')]
 # No selected target interior remains: original target-only positions are unused after face exclusion.
 sel=L!=name;p=np.vstack([P,H]);i=np.vstack([I[sel],HI+len(P)]);labels=np.r_[L[sel],HL];u=np.unique(i);i=np.searchsorted(u,i);p=p[u]
 O=D/'observations';O.mkdir(exist_ok=True);K=D/'private-host';K.mkdir(mode=0o700,exist_ok=True);np.savez(K/'known-nonselected-context.npz',P=p,I=i,labels=labels)
 # Fitter reads only context artifact, prior B physical P/I and actual observed q (2D-derived). No source true selected target file.
 # Preserve exact host selected triangle tuples (all known nonselected source).
 assert np.array_equal(p[i],np.vstack([P[I[sel]],H[HI]]))
 b=np.load(p0);v,t=b['P'],b['I'];target6=labels=='front-edge-6';ix=np.flatnonzero(target6)
 pairs=cross_exact(v.astype(float),t,p.astype(float),i[ix])
 y=v[:128].reshape(16,8,3).mean(1)[:,1];frac=(v[t[pairs[:,0]]].mean(1)[:,1]-y[0])/(y[-1]-y[0]);assert len(pairs)==36 and np.sum(frac>.15)==11
 witness={'targetCategory':'front-edge-6','strictPairs':len(pairs),'offRootPairs':int(np.sum(frac>.15)),'signedRootRange':[float(frac.min()),float(frac.max())],'selectedCandidateTriangleIDs':sorted(set(pairs[:,0].tolist())),'all36StrictPairs':[[int(a),int(ix[c])]for a,c in pairs]}
 a=np.load(src);E,F=a['P'],a['I'];camera=q['cameras'][0];rows=[];font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';Fnt=ImageFont.truetype(font,22);small=ImageFont.truetype(font,14);S=300;board=Image.new('RGB',(S*4,S+70),'#eeeae2');dr=ImageDraw.Draw(board);dr.text((8,4),'Actual new oblique evidence | front-edge-1 local root rail',font=Fnt,fill='#25435a');dr.text((8,32),'Native source vs frozen B pointed lens, true known metric camera; no target depth or native interior supplied to fit.',font=small,fill='#25435a')
 for j,yaw in enumerate([45,-45]):
  c=Camera(camera['target_m'],camera['picture_height_m'],yaw,0,(512,512));h,bb,dd=raster(c(E),F,c.size,one_sided=False);m=h>=0;im=clay(E,F,h,c);d=O/f'y{yaw:+03d}-source';Image.fromarray(m.astype('uint8')*255).save(str(d)+'-mask.png');Image.fromarray(im).save(str(d)+'-clay.png')
  hb,_,_=raster(c(v),t,c.size,one_sided=False);bm=clay(v,t,hb,c)
  for k,z0 in enumerate([im,bm]):
   x=(j*2+k)*S;board.paste(Image.fromarray(z0).resize((S,S)),(x,60));dr.text((x+4,60+S+2),f'{yaw:+}° '+('native source'if k==0 else 'frozen B'),font=small,fill='#25435a')
  rows.append({'yaw':yaw,'camera':c.describe(),'sourceMaskSHA':sha(str(d)+'-mask.png'),'sourceClaySHA':sha(str(d)+'-clay.png')})
 board.save(D/'actual-new-oblique-evidence.jpg',quality=92)
 (D/'observations'/'observed-case.json').write_text(json.dumps({'scope':'actual 2D measured controls; no true target geometry','priorBPhysicalSHA':sha(p0),'priorBGLBSHA':f['standardGLBSha'],'observedControls':q,'newOblique':rows,'sanitizedHostSHA':sha(K/'known-nonselected-context.npz'),'elapsedAcquisitionSeconds':time.monotonic()-st},indent=2)+'\n')
 (D/'known-host-receipt.json').write_text(json.dumps({'selectedTargetRemoved':name,'knownHostActualTriangleTuplesExact':True,'knownHostV':len(p),'knownHostT':len(i),'nativeTargetOnlyUnusedVerticesRemoved':True,'sourceWholeContextSHA':sha(ctx),'sanitizedHostSHA':sha(K/'known-nonselected-context.npz'),'actualBFront6Witness':witness,'sourceTrueTargetPrivateSHA':sha(src)},indent=2)+'\n')
 print(witness)
