"""Hidden actual source marker truth and independent held views after joint candidate freeze."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from photometry import SIZE,SC,TRAIN,HELD,camera
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/k)==h for k,h in f['files'].items()) and not list((D/'evaluation').iterdir())
 return [json.loads((D/f'candidate/{a}.json').read_text())for a in ['A','B']]
def score(name,data,truth,held):
 T={m['marker']:m for m in truth};sol={m['marker']:m for m in data['accepted']};assert set(sol)<=set(T)
 errors=[];details=[];by=[]
 for n in data['markerRoster']:
  m=T.get(n);s=sol.get(n);e=None if s is None else float(np.linalg.norm(np.array(s['xyz'])-m['P'])*1000)
  if e is not None:errors.append(e)
  by.append({'marker':n,'component':int(n[1]),'valid':m is not None,'accepted':s is not None,'trueErrorMm':e})
  for i,o in enumerate(held):
   if n not in o or s is None:continue
   p=np.array(s['xyz'])@camera(*HELD[i]).T;uv=p[:2]*[SC,-SC]+SIZE/2;ref=np.array(o[n])+.5
   details.append({'view':i,'marker':n,'projectedXY':uv.tolist(),'targetPixel':o[n],'errorPx':float(np.linalg.norm(uv-ref))})
 return {'method':name,'target':16,'validSourceMarkers':len(T),'observations':sum(len(x['observedViews'])for x in data['trace']),'accepted':len(errors),'coverage':len(errors)/16,'acceptedPerComponent':[sum(q['accepted'] and q['component']==k for q in by)for k in range(4)],'trueRmsMm':float(np.sqrt(np.mean(np.asarray(errors)**2)))if errors else None,'trueP95Mm':float(np.percentile(errors,95))if errors else None,'heldVisiblePredictions':len(details),'heldTrueObservable':sum(len(x)for x in held),'heldMeanPx':float(np.mean([r['errorPx']for r in details]))if details else None,'heldMaxPx':float(max(r['errorPx']for r in details))if details else None,'byMarker':by,'heldDetails':details,'fitSeconds':data['runtimeSeconds']}
def board(obs,rgb,met):
 W,H=260,280;font=ImageFont.truetype('DejaVuSans.ttf',15);sm=ImageFont.truetype('DejaVuSans.ttf',11)
 im=Image.new('RGB',(4*W,2*H+50),(246,244,241));d=ImageDraw.Draw(im)
 d.text((8,4),'Actual novel held: unconditional dihedral A vs visible feature selection B (source-assisted)',font=font,fill='black')
 d.text((8,24),'Blue ring = actual visible target; green = frozen predicted point. Different marker rosters, no mesh fit.',font=sm,fill='black')
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[i])
  for j in range(2):
   arr=src.copy();dr=ImageDraw.Draw(arr)
   for x,y in obs[j][i].values():dr.ellipse((x-7,y-7,x+7,y+7),outline=(0,120,245),width=3)
   for q in met[j]['heldDetails']:
    if q['view']==i:
     x,y=q['projectedXY'];dr.ellipse((x-4,y-4,x+4,y+4),fill=(0,225,80),outline=(0,100,0))
   d.text((i*W+5,50+j*H),f'{ang[0]}°/{ang[1]}° '+(['A dihedral','B visible'][j]),font=sm,fill='black')
   im.paste(arr.resize((W,W)),(i*W,50+j*H+18))
 im.save(D/'evaluation/held-visible-selection-private.jpg',quality=91)
def main():
 aa,bb=verify()
 from source_oracle import source,render
 from marker_capture import initial,selected,source_oracle_observe
 P,F,I,A,stats=source();ann=json.loads((D/'annotation/marks.json').read_text());ini=initial(P,F,I);B,status=selected(P,F,I,ann,ini)
 assert status==json.loads((D/'train/manual-validity.json').read_text())['status']
 ho=[[],[]];rgb=[]
 for ang in HELD:
  vi,im=render(P,F,I,camera(*ang));rgb.append(im)
  for i,truth in enumerate([A,B]):ho[i].append(source_oracle_observe(P,F,I,truth,ang,vi))
 a,b=score('A',aa,A,ho[0]),score('B',bb,B,ho[1])
 gate={'coverage':b['coverage']>=.75,'gain':b['coverage']>=a['coverage']+.15,'componentBalance':min(b['acceptedPerComponent'])>=2,'absolute3D':b['trueRmsMm'] is not None and b['trueRmsMm']<=1. and b['trueP95Mm']<=1.5,'no3DRegression':a['trueRmsMm'] is not None and b['trueRmsMm'] is not None and b['trueRmsMm']<=a['trueRmsMm']+.3,'absoluteHeld':b['heldMeanPx'] is not None and b['heldMeanPx']<=1.5,'noHeldRegression':a['heldMeanPx'] is not None and b['heldMeanPx'] is not None and b['heldMeanPx']<=a['heldMeanPx']+.5}
 out={'actualSource':stats,'sourceAssistedOracle':True,'methods':[a,b],'gate':gate,'passed':all(gate.values()),'manualEffort':{'target':16,'marked':len(ann['markers']),'valid':len(B),'startedUTCUpperBound':ann['manualStartedUTCUpperBound'],'finishedUTC':ann['manualFinishedUTC']}}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=1,allow_nan=False));board(ho,rgb,[a,b])
 for m in [a,b]:print({k:v for k,v in m.items()if k not in ['byMarker','heldDetails']})
 print('gate',gate,'pass',out['passed'])
if __name__=='__main__':main()
