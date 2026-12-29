from pathlib import Path
import os
import sys,json,hashlib,ast,time
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.stats import qmc
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
W=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_EAR_C_WORK']).resolve(strict=True);sys.path.insert(0,str(R))
from acquire import *
W=Path(__file__).resolve().parent;R=Path(os.environ['ANIMAKE_EAR_C_WORK']).resolve(strict=True)
from strict_crossing_gate import exact,cross_exact,mesh
from tiny_glb import write
required={'closest','areas','sample','stats','geometry','area_norm','maskmetric','draw','combo','xdepth'}
src=ast.parse((R/'evaluate.py').read_text());xs=[x for x in src.body if isinstance(x,ast.FunctionDef)and x.name in required];assert set(x.name for x in xs)==required
exec(compile(ast.Module(body=xs,type_ignores=[]),'helpers','exec'))
def shaP(p):return sha(Path(p).read_bytes())
f=json.loads((W/'candidate-freeze.json').read_text());bank=np.load(W/'proposal-bank.npz');assert shaP(W/'proposal-bank.npz')==f['bankSHA']
base=np.load(W/'base-natural-C.npz');a=np.load(W/'candidate-A.npz');b=np.load(W/'candidate-B.npz')
assert shaP(W/'candidate-A.npz')==f['selected']['A']['sha']and shaP(W/'candidate-B.npz')==f['selected']['B']['sha']
C,I=base['P'],base['I'];assert np.array_equal(C,bank['P'][0])and np.array_equal(I,bank['I'])
g,e,s=original();P,T=g['P'],g['T'];hi=np.unique(T[~e]);li=np.unique(T[e]);H,HT=P[hi],np.searchsorted(hi,T[~e]);E,ET=P[li],np.searchsorted(li,T[e]);host=np.load(W/'host.npz');assert np.array_equal(H,host['P'])and np.array_equal(HT,host['I'])
st=time.monotonic()
# Explicit evaluator-only oracle: same frozen 65 proposals, source 3D never used by ordinary A/B fitter.
src2=sample(E,ET,512);sv=[]
for k,U in enumerate(bank['P']):
 r=float((closest(src2,U,I)[2].mean()+closest(sample(U,I,512),E,ET)[2].mean())*.5*1000);sv.append(r)
o=int(np.argmin(sv));O=bank['P'][o];np.savez(W/'candidate-oracle-O.npz',P=O,I=I,q=bank['params'][o])
oracle={'sameFrozenBankSHA':f['bankSHA'],'meanTwoWay512SampleSurfaceMm':sv,'selected':o,'q':bank['params'][o].tolist(),'selectedSHA':shaP(W/'candidate-oracle-O.npz'),'scope':'actual true source3D oracle scorer after A/B candidate freeze only, no extra proposed geometry'}
(W/'oracle-readback.json').write_text(json.dumps(oracle,indent=2)+'\n')
arms={'C':C,'A':a['P'],'B':b['P'],'O':O};fix=np.r_[np.arange(32),193]
root=np.isin(I,fix).all(1);assert root.sum()==48 and all(np.array_equal(p[fix],C[fix])for p in arms.values())
real=combo(H,HT,E,ET);parts={k:combo(H,HT,U,I)for k,U in arms.items()}
def full(p,t,sel,cam):
 h,_,_=raster(cam(p),t,cam.size,one_sided=False);return h>=0
# New held source captures only after all candidate choices; no reuse controlled injected cases.
HELD=[(17,0),(57,0),(112,0),(152,0),(177,0),(72,-15),(72,15),(122,-15),(122,15)];train=[(0,0),(45,0),(90,0)];rows=[];out=W/'held';out.mkdir(exist_ok=True)
for y,p in HELD+train:
 c=camera(y,p);name=label(y,p);img,m=draw(*real,c);fm=full(*real,c)
 if (y,p)in HELD:
  Image.fromarray(img).save(out/f'{name}-clay.png');Image.fromarray(m.astype('uint8')*255).save(out/f'{name}-ear.png');Image.fromarray(fm.astype('uint8')*255).save(out/f'{name}-head.png')
 row={'view':name,'held':(y,p)in HELD,'sourceImageSHA':{k:shaP(out/f'{name}-{k}.png')for k in ['clay','ear','head']}if(y,p)in HELD else None}
 for k,z in parts.items():
  cand=draw(*z,c)[1];fullm=full(*z,c);row[k]={'ear':maskmetric(m,cand),'whole':maskmetric(fm,fullm)}
 rows.append(row)
# Actual true geometry metrics, exact fixed original source, independent root membership.
S=sample(E,ET,8192);state={};sec0=json.loads((R/'evaluation-receipt.json').read_text())['sectionRows']
origcross=cross_exact(E,ET,H,HT)
for k,U in arms.items():
 ss=stats(closest(S,U,I)[2]);cs=stats(closest(sample(U,I),E,ET)[2]);pairs=cross_exact(U,I,H,HT);sections=[]
 for r in sec0:
  x,y=r['xy'];wy=CTR[1]-(y-180)*SPAN/360;z=CTR[2]-(x-180)*SPAN/360;aa=r['actualXBoundsM'];bb=xdepth(U,I,wy,z);sections.append({'xy':r['xy'],'actualXBoundsM':aa,'candidateXBoundsM':bb,'absOuterDepthMm':None if aa is None or bb is None else abs(aa[1]-bb[1])*1000})
 state[k]={'sourceToCandidate':ss,'candidateToSource':cs,'meanDirectionalP95Mm':(ss['p95Mm']+cs['p95Mm'])/2,'meanDirectionalMeanMm':(ss['meanMm']+cs['meanMm'])/2,'geometry':geometry(U,I),'hostCross':len(pairs),'offRootCross':int((~root[pairs[:,0]]).sum()),'sectionRows':sections}
 print(k,state[k]['meanDirectionalP95Mm'],state[k]['hostCross'],state[k]['offRootCross'],flush=True)
# Actual ordinary diagnostic GLBs, no source texture/rig transplant, same immutable host P/I.
def part(n,p,t):return {'name':n,'primitives':[{'attributes':{'POSITION':p,'NORMAL':area_norm(p,t)},'indices':t.reshape(-1),'material':0}]}
glbs={}
for k in ['A','B','O']:
 p=W/f'candidate-{k}-signed-distance-diagnostic.glb';write(p,[{'name':'Frozen_Head','mesh':0},{'name':'Ear','mesh':1}],[part('Frozen_Head',H,HT),part('Ear',arms[k],I)],materials=[{'doubleSided':True,'name':'diagnostic clay'}])
 for nm,q,t in [('Frozen_Head',H,HT),('Ear',arms[k],I)]:
  _,v,i,_=mesh(p,nm,0);assert np.array_equal(v,q.astype('f4').astype(float))and np.array_equal(i,t)
 glbs[k]=shaP(p)
# Actual closeup board source/C/A/B/oracle, all fixed source images and actual current candidate.
font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';F=ImageFont.truetype(font,20);sm=ImageFont.truetype(font,13);av=[(0,0),(45,0),(90,0),(112,0),(152,0)];SS=230
board=Image.new('RGB',(SS*5,(SS+22)*5+64),'#eeeae2');dr=ImageDraw.Draw(board)
dr.text((9,4),'Naturally imperfect real Akane ear | practical 2D signed regional corrections',font=F,fill='#25435a')
dr.text((9,30),'Actual native source vs existing C vs global A / local B / source-3D-only oracle O; all same host and candidate topology.',font=sm,fill='#25435a')
for i,(y,p)in enumerate(av):
 c=camera(y,p);imgs=[draw(*real,c)]+[draw(*parts[k],c)for k in ['C','A','B','O']];both=np.argwhere(np.logical_or.reduce([x[1]for x in imgs]));lo=np.maximum(both.min(0)-9,0);hi=np.minimum(both.max(0)+10,360)
 for j,(im,m)in enumerate(imgs):
  crop=Image.fromarray(im[lo[0]:hi[0],lo[1]:hi[1]]);fac=min(SS/crop.width,SS/crop.height);crop=crop.resize((round(crop.width*fac),round(crop.height*fac)),Image.Resampling.NEAREST);yy=64+j*(SS+22);board.paste(crop,(i*SS+(SS-crop.width)//2,yy+(SS-crop.height)//2));dr.text((i*SS+5,yy+SS+3),['Native true','Existing C (natural error)','A global silhouette','B localized pixel intervals','O true 3D oracle'][j],font=sm,fill='#25435a')
 dr.text((i*SS+5,48),f'{y}° '+('training'if (y,p)in train else 'new held'),font=sm,fill='#25435a')
board.save(W/'actual-natural-ear-comparison.jpg',quality=92)
# Show attainable input/diagnostic signed 2D distances at actual initial + corrected masks.
# All masks rendered pixels, no source landmark coordinate or true P in row distances.
fit=json.loads((W/'fit-receipt.json').read_text());init=fit['details'][0];best=next(q for q in fit['details']if q['id']==fit['selected']['B']['id'])
SIZ=320;board=Image.new('RGB',(3*SIZ,(SIZ+65)*2+60),'#eeeae2');dr=ImageDraw.Draw(board)
dr.text((9,4),'Actual visible raster support | localized signed intervals (no vertex correspondence)',font=F,fill='#25435a')
dr.text((9,30),'Red source, cyan existing C or B. Arrows are actual row signed supports in same image coordinates; source-assisted foreground IDs.',font=sm,fill='#25435a')
for i,y in enumerate([0,45,90]):
 c=camera(y,0);src,ms=draw(*real,c)
 for j,(name,row)in enumerate([('C',init),('B',best)]):
  img,m=draw(*parts[name],c);both=np.argwhere(ms|m);lo=np.maximum(both.min(0)-10,0);hi=np.minimum(both.max(0)+10,360)
  im=np.full_like(img,244);im[ms&~binary_erosion(ms)]=[220,50,40];im[m&~binary_erosion(m)]=[31,160,195];im=Image.fromarray(im);draw0=ImageDraw.Draw(im)
  for q in row['detail'][i]['local']['rows']:
   yy=q['rowPx180']*2;u=q['source'];v=q['candidate']
   if v is None:continue
   for aa,bb in zip(u,v):draw0.line((2*aa,yy,2*bb,yy),fill='#7272aa',width=1);draw0.ellipse((2*bb-1,yy-1,2*bb+1,yy+1),fill='#007b99')
  crop=im.crop((lo[1],lo[0],hi[1],hi[0]));fac=min(SIZ/crop.width,SIZ/crop.height);crop=crop.resize((round(crop.width*fac),round(crop.height*fac)),Image.Resampling.NEAREST);yy=58+j*(SIZ+65);board.paste(crop,(i*SIZ+(SIZ-crop.width)//2,yy+(SIZ-crop.height)//2));rr=row['detail'][i]['local'];dr.text((i*SIZ+5,yy+SIZ+5),f'{name} | {y}° | edge {rr["earBoundaryPx360"]:.2f}px',font=sm,fill='#25435a')
  tb=rr['signedTopBottomPx360'];dr.text((i*SIZ+5,yy+SIZ+25),f'Signed top/bottom {tb} px',font=sm,fill='#25435a')
board.save(W/'actual-signed-region-diagnostics.jpg',quality=92)
hr=[x for x in rows if x['held']]
def avg(k,part,v):return float(np.mean([q[k][part][v]for q in hr if q[k][part][v]is not None]))
agg={k:{'trueP95Mm':state[k]['meanDirectionalP95Mm'],'trueMeanMm':state[k]['meanDirectionalMeanMm'],'heldEarBoundaryPx':avg(k,'ear','meanBoundaryPx360'),'heldEarIoU':avg(k,'ear','iou'),'heldWholeBoundaryPx':avg(k,'whole','meanBoundaryPx360'),'heldWholeIoU':avg(k,'whole','iou'),'hostCross':state[k]['hostCross'],'offRootCross':state[k]['offRootCross'],'selfStrict':state[k]['geometry']['selfStrict']}for k in arms}
res={'elapsedEvalSec':time.monotonic()-st,'aggregate':agg,'views':rows,'physicalAndTrueGeometry':state,'sourceNativeHostStrict':len(origcross),'oracleSelected':oracle,'actualGLBSha':glbs,'wholeHostExact':True,'root33VertexExact':True,'actualBoardsSha':{n:shaP(W/n)for n in ['actual-natural-ear-comparison.jpg','actual-signed-region-diagnostics.jpg']},'gates':{'trueBvsA10pct':1-agg['B']['trueP95Mm']/agg['A']['trueP95Mm']>=.10,'heldBvsA10pct':1-agg['B']['heldEarBoundaryPx']/agg['A']['heldEarBoundaryPx']>=.10,'heldIoUNonworse':all(q['A']['ear']['iou']-q['B']['ear']['iou']<=.03 for q in hr),'physicalB':state['B']['geometry']['selfStrict']==0 and state['B']['geometry']['degenerate']==0 and state['B']['geometry']['sameDirected']==0 and state['B']['hostCross']<=min(state['C']['hostCross'],state['A']['hostCross'])and state['B']['offRootCross']<=min(state['C']['offRootCross'],state['A']['offRootCross'])}}
(W/'evaluation-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(agg,res['gates'],flush=True)
