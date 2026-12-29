"""Development-only actual ordinary RGB marker color support from real native source; no target or mirror candidate."""
from pathlib import Path
# Reuse source-only loader without rerendering the original board/receipt by importing definitions prefix.
p=Path(__file__).resolve().parent/'qualify.py';src=p.read_text();exec(src[:src.index('views=(0,')])
from scipy.ndimage import label
def cue(im,marker,palette):
 q=(im[:,:,None,:]==palette[None,None,:,:]).all(3).any(2)
 if marker=='nativeLegRing':
  y=np.arange(im.shape[0])[:,None];q&=(y>=160)&(y<=226)
 return q
out={}
for marker,obj,center,span in [('nativeHairpin',head,[0,1.33,.035],.35),('nativeLegRing',leg,[0,.61,.02],.36)]:
 im,own=render(obj,0,center,span);u,c=np.unique(im[own==1],axis=0,return_counts=True);palette=u[c>=2];print(marker,'palette',palette.tolist(),c[c>=2].tolist())
 rows=[]
 for yaw in (0,-45,45,-75,75,-135,135,180):
  im,own=render(obj,yaw,center,span);t=own==1;q=cue(im,marker,palette);n=q.sum();m=t.sum();k=(q&t).sum();rows.append({'yaw':yaw,'actualRGBMarkerPixels':int(n),'actualTrueMarkerPixels':int(m),'RGBPrecision':float(k/n)if n else None,'RGBRecall':float(k/m)if m else None})
 out[marker]={'sourcePaletteRGB':palette.tolist(),'actualSourceNeutralPaletteCounts':c[c>=2].tolist(),'onlySourceDevPalette':True,'actualSourceReadback':rows}
print(json.dumps(out,indent=2));(D/'source-color-cue-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print('SHA',sha((D/'source-color-cue-qualification.json').read_bytes()))
