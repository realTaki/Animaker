"""Actual truth only after joint frozen acquisition, no tuning."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from photometry import SIZE,SC,HELD
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/k)==h for k,h in f['files'].items()) and not list((D/'evaluation').iterdir())
 pre=json.loads((D/'mixed-freeze-before-baseline.json').read_text());assert pre['HNotAcquired'] and all(sha(D/k)==v for k,v in pre['files'].items())
 return [json.loads((D/f'candidate/{a}.json').read_text())for a in ['H','M']]
def score(name,data,truth,obs):
 T={m['marker']:m for m in truth};assert list(T)==data['markerRoster']
 errors=[];held=[];bm=[];sol={m['marker']:m for m in data['accepted']}
 for m in truth:
  label=m['marker'];acc=sol.get(label);er=None if acc is None else float(np.linalg.norm(np.array(acc['xyz'])-m['P'])*1000)
  if er is not None:errors.append(er)
  bm.append({'marker':label,'component':m['label'],'heightBin':m['bin'],'dihedralDeg':m['dihedralDeg'],'accepted':acc is not None,'trueErrorMm':er})
  for i,v in enumerate(obs):
   if label not in v['marks'] or acc is None:continue
   p=np.array(acc['xyz'])@np.array(v['camera']).T;uv=p[:2]*[SC,-SC]+SIZE/2;ref=np.array(v['marks'][label])+.5
   held.append({'view':i,'marker':label,'projectedXY':uv.tolist(),'targetPixel':v['marks'][label],'errorPx':float(np.linalg.norm(uv-ref))})
 n=len(T)
 return {'method':name,'selected':n,'observations':sum(len(t['observedViews'])for t in data['trace']),'accepted':len(errors),'coverage':len(errors)/n if n else 0,'trueRmsMm':float(np.sqrt(np.mean(np.array(errors)**2)))if errors else None,'trueP95Mm':float(np.percentile(errors,95))if errors else None,'heldVisiblePredictions':len(held),'heldTrueObservable':sum(len(v['marks'])for v in obs),'heldMeanPx':float(np.mean([q['errorPx']for q in held]))if held else None,'heldMaxPx':float(max(q['errorPx']for q in held))if held else None,'byMarker':bm,'heldDetails':held,'fitSeconds':data['runtimeSeconds'],'acquisitionWallSeconds':data['acquisitionWallSeconds']}
def board(obs,rgb,met):
 W,H=250,273;f=ImageFont.truetype('DejaVuSans.ttf',14);sm=ImageFont.truetype('DejaVuSans.ttf',11)
 im=Image.new('RGB',(4*W,3*H+50),(246,244,241));d=ImageDraw.Draw(im)
 d.text((8,3),'New actual Ayaka hair + head/body occlusion; eight-view H vs prospective mixed M',font=f,fill='black')
 d.text((8,22),'Blue=actual visible source edge landmark; green=predicted point. No reconstructed model.',font=sm,fill='black')
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[i])
  for j in range(3):
   arr=src.copy();dr=ImageDraw.Draw(arr)
   for x,y in obs[i]['marks'].values():dr.ellipse((x-7,y-7,x+7,y+7),outline=(0,120,245),width=3)
   if j:
    for q in met[j-1]['heldDetails']:
     if q['view']==i:
      x,y=q['projectedXY'];dr.ellipse((x-4,y-4,x+4,y+4),fill=(0,225,80),outline=(0,100,0))
   d.text((i*W+5,50+j*H),f'{ang[0]}°/{ang[1]}° '+(['actual markers','H','M'][j]),font=sm,fill='black')
   im.paste(arr.resize((W,W)),(i*W,50+j*H+18))
 im.save(D/'evaluation/held-adaptive-private.jpg',quality=91)
def main():
 hh,mm=verify()
 from capture import source,capture
 P,F,I,truth,stats=source()
 # Actual true held renders only after freeze verified.
 obs=[];rgb=[]
 for ang in HELD:
  a,b=capture(P,F,I,truth,ang);obs.append(a);rgb.append(b)
 h,m=score('H',hh,truth,obs),score('M',mm,truth,obs)
 gate={'coverage':m['coverage']>=.75,'gain':m['coverage']>=h['coverage']+.15,'absolute3D':m['trueRmsMm'] is not None and m['trueRmsMm']<=1. and m['trueP95Mm']<=1.5,'no3DRegression':h['trueRmsMm'] is not None and m['trueRmsMm'] is not None and m['trueRmsMm']<=h['trueRmsMm']+.3,'absoluteHeld':m['heldMeanPx'] is not None and m['heldMeanPx']<=1.5,'noHeldRegression':h['heldMeanPx'] is not None and m['heldMeanPx'] is not None and m['heldMeanPx']<=h['heldMeanPx']+.5}
 out={'actualSource':stats,'selectedMarkers':len(truth),'sourceAssistedOracle':True,'methods':[h,m],'gate':gate,'passed':all(gate.values())}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=1,allow_nan=False));board(obs,rgb,[h,m])
 for x in [h,m]:print({k:v for k,v in x.items()if k not in ['byMarker','heldDetails']})
 print('gate',gate,'pass',out['passed'])
if __name__=='__main__':main()
