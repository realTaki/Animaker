"""Actual geometry truth and held visible marker projection only after candidate freeze."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from photometry import SIZE,SC,HELD,camera
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/k)==h for k,h in f['files'].items()) and not list((D/'evaluation').iterdir())
 return [json.loads((D/f'candidate/{a}.json').read_text())for a in ['H','E']]
def score(name,data,truth,obs):
 T={m['marker']:m for m in truth};assert list(T)==data['markerRoster']
 errors=[];held=[];byMarker=[];sol={m['marker']:m for m in data['accepted']}
 for m in truth:
  label=m['marker'];acc=sol.get(label)
  er=None if acc is None else float(np.linalg.norm(np.array(acc['xyz'])-m['P'])*1000)
  if er is not None:errors.append(er)
  byMarker.append({'marker':label,'component':m['label'],'heightBin':m['bin'],'dihedralDeg':m['dihedralDeg'],'accepted':acc is not None,'trueErrorMm':er})
  for i,v in enumerate(obs):
   if label not in v['marks'] or acc is None:continue
   p=np.array(acc['xyz'])@np.array(v['camera']).T;uv=p[:2]*[SC,-SC]+SIZE/2
   ref=np.array(v['marks'][label])+.5;e=float(np.linalg.norm(uv-ref));held.append({'view':i,'marker':label,'projectedXY':uv.tolist(),'targetPixel':v['marks'][label],'errorPx':e})
 n=len(data['markerRoster']);visible=sum(len(t['observedViews'])for t in data['trace']);truthHeldVisible=sum(len(v['marks'])for v in obs)
 return {'method':name,'selected':n,'observations':visible,'accepted':len(errors),'coverage':len(errors)/n if n else 0,'trueRmsMm':float(np.sqrt(np.mean(np.array(errors)**2)))if errors else None,'trueP95Mm':float(np.percentile(errors,95))if errors else None,'heldVisiblePredictions':len(held),'heldTrueObservable':truthHeldVisible,'heldMeanPx':float(np.mean([q['errorPx']for q in held]))if held else None,'heldMaxPx':float(max(q['errorPx']for q in held))if held else None,'byMarker':byMarker,'heldDetails':held,'runtimeSeconds':data['runtimeSeconds']}
def board(obs,rgb,metrics):
 W,H=250,273;font=ImageFont.truetype('DejaVuSans.ttf',14);sm=ImageFont.truetype('DejaVuSans.ttf',11)
 im=Image.new('RGB',(4*W,3*H+52),(246,244,241));d=ImageDraw.Draw(im)
 d.text((8,4),'Actual held surface-edge landmark oracle; H vs same yaw with elevations E',font=font,fill='black')
 d.text((8,23),'Blue ring = true visibly marked pixel; green = frozen predicted pixel. No fitted mesh.',font=sm,fill='black')
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[i])
  for j in range(3):
   ar=src.copy();dr=ImageDraw.Draw(ar)
   for p in obs[i]['marks'].values():
    x,y=p;dr.ellipse((x-4,y-4,x+4,y+4),outline=(0,122,250),width=2)
   if j:
    for q in metrics[j-1]['heldDetails']:
     if q['view']==i:
      x,y=q['projectedXY'];dr.ellipse((x-2,y-2,x+2,y+2),fill=(10,238,60),outline=(0,80,0))
   d.text((i*W+4,52+j*H),f'{ang[0]}°/{ang[1]}° '+(['actual markers','H','E'][j]),font=sm,fill='black')
   im.paste(ar.resize((W,W)),(i*W,52+j*H+19))
 im.save(D/'evaluation/held-ridge-oracle-private.jpg',quality=91)
def main():
 hh,ee=verify()
 from capture import P,F,clip,landmarks,marker_capture,TRAIN,ELEV
 v,f,ids=clip(P,F);t=landmarks(v,f,ids);assert t
 # Recreate observed source capture exactly; source truth introduced after freeze only.
 for a,ang in [('H',TRAIN),('E',ELEV)]:
  obs,rgb=marker_capture(v,f,ids,t,ang);prev=json.loads((D/f'train/{a}-observations.json').read_text())
  assert prev['views']==obs and prev['markers']==[m['marker']for m in t]
  for i,s in enumerate(rgb):assert np.array_equal(np.asarray(Image.open(D/f'train/{a}-{i:02}.png')),s)
 held,rgb=marker_capture(v,f,ids,t,HELD)
 h,e=score('H',hh,t,held),score('E',ee,t,held)
 gate={'coverage':e['coverage']>=.75,'gain':e['coverage']>=h['coverage']+.15,'absolute3D':e['trueRmsMm'] is not None and e['trueRmsMm']<=.7 and e['trueP95Mm']<=1.,'no3DRegression':h['trueRmsMm'] is not None and e['trueRmsMm'] is not None and e['trueRmsMm']<=h['trueRmsMm']+.15,'absoluteHeld':e['heldMeanPx'] is not None and e['heldMeanPx']<=1.5,'noHeldRegression':e['heldMeanPx'] is not None and h['heldMeanPx'] is not None and e['heldMeanPx']<=h['heldMeanPx']+.5}
 out={'actualSource':{'vertices':len(v),'triangles':len(f),'components':len(set(ids)),'selectedMarkers':len(t)},'sourceOracleAssistance':True,'methods':[h,e],'gate':gate,'passed':all(gate.values())}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=1,allow_nan=False));board(held,rgb,[h,e])
 for x in (h,e):print({k:v for k,v in x.items()if k not in ['byMarker','heldDetails']})
 print('gate',gate,'pass',out['passed'])
if __name__=='__main__':main()
