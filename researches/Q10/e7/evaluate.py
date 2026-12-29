"""Independent actual native held-view pigment evaluation, same fixed geometry."""
from pathlib import Path
import sys,json,time
import numpy as np
from scipy.ndimage import binary_erosion
from PIL import Image,ImageDraw,ImageFont
import native as n
repo,wd,src=map(Path,sys.argv[1:]);n.setup(repo);T0=time.monotonic()
cfg=json.load(open(wd/'config.json'));sel=json.load(open(wd/'selected.json'));ext=json.load(open(wd/'held-extension.json'))
assert n.sha(src)==cfg['sourceSHA'];assert not (wd/'held-result.json').exists()
for mf in ('candidate-freeze.sha256','held-eval-prereg.sha256'):
 for l in (wd/mf).read_text().splitlines():
  h,p=l.split('  ',1);assert n.sha(wd/p)==h,p
export=json.load(open(wd/'export-result.json'));fit=json.load(open(wd/'fit-result.json'));samples=np.load(wd/'sample-private.npz');est=np.load(wd/'estimates-private.npz')
g=n.scene(src,texture=True);assert g['textureSHA']==cfg['textureSHA']
models={'source':n.mips(g['texture'])}
for arm in 'ABC':
 p=wd/f'{arm}-actual.glb';assert n.sha(p)==export['arms'][arm]['nativeGLBSHA'];x=n.scene(p,texture=True);assert np.array_equal(x['P'],g['P'])and np.array_equal(x['F'],g['F'])
 models[arm]=n.mips(x['texture'])
S=cfg['atlasSize'];xy=samples['xy'];direct={}
for arm in 'ABC':
 d=np.zeros((S,S),bool);d[xy[:,1],xy[:,0]]=est[arm+'_direct'];direct[arm]=d
roster=[('original',i,y,p)for i,(y,p)in enumerate(cfg['held'])]+[('added',i,y,p)for i,(y,p)in enumerate(ext['addedHeld'])]
views=[];images={};chosen=sel['selected']
def errstat(a):
 if not len(a):return {'count':0,'mean':None,'p95':None}
 return {'count':int(len(a)),'mean':float(a.mean()),'p95':float(np.quantile(a,.95))}
for kind,i,yaw,pitch in roster:
 key=f'{kind}-{i}';cam=n.camera(cfg,yaw,pitch);r=n.render_geo(g,cam);own=r['owner'];target=np.isin(own,chosen)
 common=np.zeros_like(target)
 for k in chosen:common|=binary_erosion(own==k,iterations=1)
 count=int(common.sum());raw=int(target.sum())
 # Exactly same native source/target P/I/camera/foreground ownership; no shape mask change.
 srcRGB=n.albedo(g,cam,r,models['source'])
 colors={arm:n.albedo(g,cam,r,models[arm])for arm in 'ABC'}
 out={'view':key,'roster':kind,'yaw':yaw,'pitch':pitch,'rawSelectedPixels':raw,'scoredSelectedPixels':count,'status':'qualified'if count>=ext['scoreVisibleMinimumPixelsEach']else 'abstain-insufficient-visible-source-support','perChartVisiblePixels':{str(k):int((own==k).sum())for k in chosen},'arms':{}}
 if count>=ext['scoreVisibleMinimumPixelsEach']:
  # All common pixels share exact same selected native chart.
  local=r['local'][common];face=g['hairF'][local];uv=np.einsum('ij,ijk->ik',r['bary'][common],g['UV'][face]);ti=np.clip(np.floor(uv*S).astype(int),0,S-1)
  src_selected=srcRGB[common].astype(float)
  for arm,cc in colors.items():
   pixel_err=np.abs(cc[common].astype(float)-src_selected).mean(1)
   d=direct[arm][ti[:,1],ti[:,0]]
   # True strong observed luma gradients *inside the same visible material*,
   # no depth/groove inference; this is a descriptive pigment preservation metric.
   so=srcRGB.astype(float)@np.array([.2126,.7152,.0722]);co=cc.astype(float)@np.array([.2126,.7152,.0722]);ge=[];kept=[];num=0
   for ax in (0,1):
    a,b=(np.s_[:-1,:],np.s_[1:,:])if ax==0 else(np.s_[:,:-1],np.s_[:,1:])
    ok=common[a]&common[b]&(own[a]==own[b]);ds=so[b]-so[a];dc=co[b]-co[a];m=ok&(abs(ds)>=12)
    ge.extend(abs(dc[m]-ds[m]).tolist());kept.extend((abs(dc[m])>=12).tolist());num+=int(m.sum())
   out['arms'][arm]={'pixelMAE255':errstat(pixel_err),'nearestUVTexelDirect':errstat(pixel_err[d]),'nearestUVTexelFilled':errstat(pixel_err[~d]),'directHeldFraction':float(d.mean()),
     'sameChartTrueContrastNeighborCount':num,'lumaGradientAbsError255':errstat(np.array(ge)),'trueContrastStillGe12Fraction':float(np.mean(kept))if kept else None}
 else:
  # No fake zero MAE on occulted selected charts.
  for arm in 'ABC':out['arms'][arm]={'pixelMAE255':{'count':0,'mean':None,'p95':None}}
 views.append(out);print(key,raw,count,[out['arms'][a]['pixelMAE255']['mean']for a in 'ABC'],flush=True)
 images[key]={'source':srcRGB,**colors,'owner':own,'common':common}
 # private actual held image packet, no sharing of raw images
 np.savez_compressed(wd/f'held-{key}-private.npz',source=srcRGB,**colors,owner=own.astype('<i2'),common=common)
 out['privateHeldPacketSHA']=n.sha(wd/f'held-{key}-private.npz')
def aggregate(group):
 q=[x for x in views if (group=='all'or x['roster']==group)and x['status']=='qualified'];total=sum(x['scoredSelectedPixels']for x in q)
 a={}
 for k in 'ABC':
  a[k]=float(sum(x['scoredSelectedPixels']*x['arms'][k]['pixelMAE255']['mean']for x in q)/total)if total else None
 return {'views':len(q),'scoredPixels':total,'mae255':a,'abstainedViews':[x['view']for x in views if (group=='all'or x['roster']==group)and x['status']!='qualified']}
agg={k:aggregate(k)for k in ('original','added','all')}
mae=agg['all']['mae255'];qual=agg['all']['scoredPixels']>=ext['scoreTotalMinimumPixels']and agg['added']['views']>=ext['minimumAddedVisibleViews']
gates={'actualNativeIdentityAllOtherAtlasBytesAndAllOriginalAttributes':all(x['allOtherAtlasPixelsExact']and x['allNativeGeometryRigClipsAndOtherMaterialsExact']for x in export['arms'].values()),
 'actualAggregateHeldAndAddedCoverage':bool(qual),
 'C_vs_A_aggregate_ge10pct':bool(qual and mae['C']<=.9*mae['A']),
 'C_vs_B_aggregate_ge10pct':bool(qual and mae['C']<=.9*mae['B']),
 'C_vs_A_no_qualified_view_regress':all(x['arms']['C']['pixelMAE255']['mean']<=x['arms']['A']['pixelMAE255']['mean']+max(.1*x['arms']['A']['pixelMAE255']['mean'],2)for x in views if x['status']=='qualified'),
 'C_vs_B_no_qualified_view_regress':all(x['arms']['C']['pixelMAE255']['mean']<=x['arms']['B']['pixelMAE255']['mean']+max(.1*x['arms']['B']['pixelMAE255']['mean'],2)for x in views if x['status']=='qualified'),
 'C_direct_geA_and50percent':bool(fit['result']['C']['direct']>=fit['result']['A']['direct'] and fit['result']['C']['directFraction']>=.5 and fit['result']['C']['wrongOwnerOrDepthChosen']==0)}
# Native fixed albedo comparison, source actual model (user-owned), fixed
# predeclared added views plus first original frontish camera, crop equal across arms.
W=1200;CW=400;RH=276;H=88+4*RH+76
board=Image.new('RGB',(W,H),'#f4f1ec');draw=ImageDraw.Draw(board)
try:font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',23);txt=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15)
except OSError:font=ImageFont.load_default(size=23);txt=ImageFont.load_default(size=15)
draw.text((10,8),'Actual native Pilot pigment | front-only, facing-only, owner/depth-qualified',font=font,fill='#223a4b')
draw.text((10,42),'Same original hair/UV/layout/rig; actual held intrinsic RGB, no lighting or groove geometry fit.',font=txt,fill='#304c5f')
for j,key in enumerate(['original-0','added-0','added-1']):
 r=next(x for x in views if x['view']==key);o=images[key];M=np.isin(o['owner'],chosen);yy,xx=np.where(M)
 if not len(xx):continue
 x0=max(0,int(xx.min())-12);x1=min(H if False else M.shape[1],int(xx.max())+13);y0=max(0,int(yy.min())-12);y1=min(M.shape[0],int(yy.max())+13)
 for i,k in enumerate(['source','A','B','C']):
  x=j*CW;y=88+i*RH;im=Image.fromarray(o[k]).crop((x0,y0,x1,y1));im.thumbnail((CW-20,RH-24))
  label=f"{key} {r['yaw']}° / "+('source'if k=='source'else k)
  if k!='source'and r['status']=='qualified':label+=f" | MAE {r['arms'][k]['pixelMAE255']['mean']:.2f}"
  draw.text((x+10,y),label,font=txt,fill='#263e50');board.paste(im,(x+(CW-im.width)//2,y+22))
y=88+4*RH
draw.text((10,y+8),f"Actual direct texels: A {fit['result']['A']['direct']:,}, B {fit['result']['B']['direct']:,}, C {fit['result']['C']['direct']:,} / {sum(x['paintedTexels']for x in sel['charts']):,}. B unsafe owner/depth {fit['result']['B']['wrongOwnerOrDepthChosen']:,}.",font=txt,fill='#263e50')
draw.text((10,y+34),f"Qualified held RGB MAE/255 A {mae['A']:.3f} B {mae['B']:.3f} C {mae['C']:.3f}; {agg['all']['views']}/8 visible panels; strict numeric {sum(gates.values())}/{len(gates)}. No art/geometry claim.",font=txt,fill='#263e50')
board.save(wd/'actual-held-board.jpg',quality=93,subsampling=0)
# Actual observed train pixel contrast vs actual ownership/depth boundary overlay.
train=np.load(wd/'train-0.npz');im=train['rgb'];own=train['owner'];dep=train['near'];m=np.isin(own,chosen);lum=im.astype(float)@np.array([.2126,.7152,.0722]);c1=np.zeros(m.shape,bool);c2=c1.copy()
for ax in (0,1):
 a,b=(np.s_[:-1,:],np.s_[1:,:])if ax==0 else(np.s_[:,:-1],np.s_[:,1:])
 avail=(m[a]|m[b])&(own[a]>=0)&(own[b]>=0);diff=abs(lum[a]-lum[b]);dz=abs(np.where(np.isfinite(dep[a]),dep[a],0)-np.where(np.isfinite(dep[b]),dep[b],0))
 c1[a]|=avail&(diff>=12)&(own[a]==own[b])&(dz<.0005)
 c2[a]|=avail&(diff>=12)&(own[a]!=own[b])&(dz>.002)
ov=im.copy();ov[c1]=[255,177,49];ov[c2]=[28,210,213]
yy,xx=np.where(m);rect=(max(0,int(xx.min())-18),max(0,int(yy.min())-18),min(im.shape[1],int(xx.max())+19),min(im.shape[0],int(yy.max())+19))
out=Image.new('RGB',(960,530),'#f4f1ec');dd=ImageDraw.Draw(out)
dd.text((14,8),'Actual train view | observed pigment contrast vs actual owner jump',font=font,fill='#223a4b');dd.text((14,40),'Amber: same chart, depth difference <.5mm. Teal: different chart, actual depth jump >2mm. Both luma contrast ≥12.',font=txt,fill='#304c5f')
for i,a in enumerate([im,ov]):
 p=Image.fromarray(a).crop(rect);p.thumbnail((460,440));out.paste(p,(i*480+(480-p.width)//2,75))
dd.text((14,492),'A color line alone is not an observed geometric groove. No change to actual surface or normals.',font=txt,fill='#304c5f')
out.save(wd/'actual-pigment-overlap.jpg',quality=92,subsampling=0)
receipt={'scope':'Native user-role same physical geometry and original texture atlas, six original independent held cameras plus two prefit source-support amendments. Input source-known oracle, no actual unknown image inference/geometric grooves.','candidateFreezeSHA':n.sha(wd/'candidate-freeze.sha256'),'heldExtensionSHA':n.sha(wd/'held-extension.json'),'sourceSHA':cfg['sourceSHA'],'heldRows':views,'aggregate':agg,
 'gates':gates,'numericCount':sum(gates.values()),'primaryAllNumeric':all(gates.values()),'heldBoardSHA':n.sha(wd/'actual-held-board.jpg'),'trainingPigmentOverlapSHA':n.sha(wd/'actual-pigment-overlap.jpg'),'elapsedSeconds':time.monotonic()-T0}
(wd/'held-result.json').write_text(json.dumps(receipt,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps({'aggregate':agg,'gates':gates},indent=2),flush=True)
