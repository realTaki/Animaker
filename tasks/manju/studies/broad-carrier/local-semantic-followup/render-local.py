"""Actual fixed source views and exact binary masks: C0 vs one C1.
Existing B historical comparator contextual only. Actual low quad edges
and depth-tested clay from standard GLB binary. No refitting."""
from pathlib import Path
import os,sys,importlib.util,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes,binary_dilation
D=Path(__file__).resolve().parent;PARENT=Path(os.environ.get('MANJU_C0_DIR',str(D.parent))).resolve()
cwd=Path.cwd();os.chdir(PARENT)
try:
 spec=importlib.util.spec_from_file_location('render_base',PARENT/'render-actual.py');R=importlib.util.module_from_spec(spec);spec.loader.exec_module(R)
finally:os.chdir(cwd)
assert hashlib.sha256((PARENT/'render-actual.py').read_bytes()).hexdigest()=='d38ea00b2b5666878a28c5444dfe61526593cef1e10f4cb5a9b81294870950e1'
W,H=R.W,R.H;C=R.C;sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
primary=[0,45,86,115,138,176];held=[76,210]
c0low=R.pbr_binary(PARENT/'native-low.glb');c0=R.pbr_binary(PARENT/'native-cc1.glb');c1low=R.pbr_binary(D/'C1-low.glb');c1=R.pbr_binary(D/'C1-cc1.glb');B=R.pbr_binary(R.B)
Q=np.array(json.loads((PARENT/'low-cage.json').read_text())['quads'],int);assert np.array_equal(c0low[1],c1low[1]) and np.array_equal(c0[1],c1[1])
prior=json.loads((PARENT/'actual-comparison-receipt.json').read_text());prev={x['frame']:x for x in prior['actualRequiredViews']+prior['actualSameVideoRegression']}
M=D/'actual-masks';M.mkdir(exist_ok=False)
def stamp(f,a,mask):
 p=M/f'{a}-f{f:03}.png';Image.fromarray(mask.astype(np.uint8)*255).save(p)
 assert np.array_equal(np.asarray(Image.open(p)),mask.astype(np.uint8)*255)
 return {'file':str(p.relative_to(D)),'sha256':sha(p),'foregroundPixels':int(mask.sum())}
def render_arm(arm,r):
 return R.raster(arm[0],arm[1],arm[2],r)
def rows(frames):
 tiles=[[]for _ in range(5)];records=[]
 for f in frames:
  r=C['frames'][str(f)];rgb,mp=R.o.paths(f);src=np.asarray(Image.open(rgb).convert('RGB'));mask=np.asarray(Image.open(mp).convert('L'))>127;valid,rect=R.allowed(f);assert not valid[:25].any()and not valid[299:].any()
  cl0,m0,_,_=render_arm(c0,r);cl1,m1,_,_=render_arm(c1,r)
  clayL,lm,ld,_=render_arm(c1low,r)
  noear=~np.isin(B[3],['ear_R','ear_L']);_,mb,_,_=R.raster(B[0],B[1][noear],B[2],r)
  # Raw EXACT scoring binary mask (foreground geometric silhouette with
  # only internal holes filled), not recovered from JPEG/color.
  mb=binary_fill_holes(mb);m0=binary_fill_holes(m0);m1=binary_fill_holes(m1)
  rec={'frame':f,'yawPriorDegrees':r['yaw'],'sourceRGBSHA256':sha(rgb),'sourceWholeMaskSHA256':sha(mp),'actualRegion':'y25..298 inclusive fixed ear exclusion','earExcludedXYXY':rect,'B':R.metrics(mask,mb,valid),'C0':R.metrics(mask,m0,valid),'C1':R.metrics(mask,m1,valid),'rawExactScoringMasks':{a:stamp(f,a,mm)for a,mm in [('B',mb),('C0',m0),('C1',m1)]}}
  assert rec['B']==prev[f]['B'] and rec['C0']==prev[f]['candidate'],(f,rec['C0'],prev[f]['candidate'])
  wm=R.wire(c1low[0],Q,ld,r);wire=(src*.76+255*.24).astype(np.uint8);wire[wm]=[8,142,214]
  co=(src*.52+255*.48).astype(np.uint8);co[binary_dilation(R.edge(mask)&valid)]=[233,40,44];co[R.edge(m0)&valid]=[228,160,0];co[binary_dilation(R.edge(m1)&valid)]=[0,182,210]
  for i,v in enumerate([src,cl0,wire,cl1,co]):tiles[i].append(Image.fromarray(v))
  rec['actualC1VisibleLowQuadWirePixels']=int(wm.sum());records.append(rec)
  print(f,'B',rec['B']['symmetricContourPx'],'C0',rec['C0']['symmetricContourPx'],'C1',rec['C1']['symmetricContourPx'],flush=True)
 return tiles,records
def board(rows,frames,title,path):
 cap=78;gap=34;width=len(frames)*W;height=cap+len(rows)*(H+gap)+58
 im=Image.new('RGB',(width,height),'#f8f6f0');d=ImageDraw.Draw(im);font=lambda s:ImageFont.load_default(size=s)
 d.text((10,9),title,font=font(30 if width>800 else 22),fill='#12263e')
 for j,f in enumerate(frames):d.text((j*W+12,51),f'f{f:03} yaw {C["frames"][str(f)]["yaw"]:+.1f}',font=font(21),fill='#12263e')
 labels=['Actual source reference','C0 original connected carrier (actual clay)','C1 actual same low quad visible wire on source','C1 single local semantic repair CC1 (actual clay)','Contours source red / C0 yellow / C1 cyan (fixed ROI)']
 for i,ts in enumerate(rows):
  y=cap+i*(H+gap);d.text((10,y+2),labels[i],font=font(20),fill='#12263e')
  for j,t in enumerate(ts):im.paste(t,(j*W,y+gap))
 d.text((10,height-45),'Frozen source camera and exact raw mask ROI; no ears/eye/mouth/hair; historical source, not true 3D.',font=font(14 if width<800 else 19),fill='#12263e')
 im.save(path,quality=89,subsampling=0)
if __name__=='__main__':
 q,t=rows(primary);board(q,primary,'Manju C0 to C1: same connected low cage, local control repair',D/'local-source-comparison.jpg')
 q,h=rows(held);board(q,held,'Same-video regression after C1 freeze',D/'local-regression-comparison.jpg')
 out={'C0LowSHA256':sha(PARENT/'native-low.glb'),'C0CC1SHA256':sha(PARENT/'native-cc1.glb'),'C1LowSHA256':sha(D/'C1-low.glb'),'C1CC1SHA256':sha(D/'C1-cc1.glb'),'camerasSHA256':sha(PARENT/'cameras.json'),'baselineBPrimarySHA256':sha(R.B),'primaryComparison':t,'sameVideoRegression':h,'actualSourceBoardSHA256':sha(D/'local-source-comparison.jpg'),'actualRegressionBoardSHA256':sha(D/'local-regression-comparison.jpg'),'scope':'Direct same original actual standard GLB renderer and exact fixed y25..298 ROI incl source-specific omitted-ear rectangles. C0/B scores exactly match old receipt. Actual raw source mask remains original external input, generated raw binary mask PNGs saved all three arms/eight frames. Only f0/f138/f86/f176 were fitted; f45/f115 comparison-only, f76/f210 historically known regression not independent blind.'}
 (D/'actual-mask-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
