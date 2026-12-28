"""Fresh actual held ground truth after joint frozen marker candidates, no prior held data."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;PREV=D.parent/'q3-visible-marker-selection-real-v1'
from policy import HELD
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text());assert all(sha(D/k)==h for k,h in f['files'].items()) and not list((D/'evaluation').iterdir())
 dec=json.loads((D/'train/extra-view-decisions.json').read_text())
 for key,p in [('baseObservationSHA256',PREV/'train/B-observations.json'),('baseCandidateSHA256',PREV/'candidate/B.json'),('baseJointFreezeSHA256',PREV/'candidate-freeze.json')]:
  assert sha(p)==dec[key]==f[key]
 return [json.loads((PREV/'candidate/B.json').read_text()),* [json.loads((D/f'candidate/{a}.json').read_text())for a in ['G','T']]]
def summarize(name,data,truth,held,camera,SIZE,SC):
 pred={m['marker']:m for m in data['accepted']};T={m['marker']:m for m in truth};err=[];he=[];by=[]
 for n in data['markerRoster']:
  p=pred.get(n);m=T[n];e=None if p is None else float(np.linalg.norm(np.array(p['xyz'])-m['P'])*1000)
  side=m['label'] in [2,3]
  if e is not None:err.append((side,e))
  by.append({'marker':n,'component':m['label'],'accepted':p is not None,'errorMm':e})
  for i,o in enumerate(held):
   if n not in o or p is None:continue
   q=np.array(p['xyz'])@camera(*HELD[i]).T;uv=q[:2]*[SC,-SC]+SIZE/2;ref=np.array(o[n])+.5;he.append({'view':i,'marker':n,'side':side,'projectedXY':uv.tolist(),'targetPixel':o[n],'errorPx':float(np.linalg.norm(uv-ref))})
 def mm(v):
  return (float(np.sqrt(np.mean(np.array(v)**2))),float(np.percentile(v,95)))if v else (None,None)
 e,p=mm([v for _,v in err]);se,sp=mm([v for s,v in err if s]);sideH=[q['errorPx']for q in he if q['side']]
 nr=[sum(x['component']==k and x['accepted']for x in by)for k in range(4)]
 return {'method':name,'totalObservations':sum(len(q['observedViews'])for q in data['trace']),'accepted':len(err),'acceptedByComponent':nr,'sideAccepted':nr[2]+nr[3],'sideCoverage':(nr[2]+nr[3])/8,'allCoverage':len(err)/16,'trueRmsMm':e,'trueP95Mm':p,'trueSideRmsMm':se,'trueSideP95Mm':sp,'heldPredictions':len(he),'heldTrueObservable':sum(len(q)for q in held),'heldMeanPx':float(np.mean([q['errorPx']for q in he]))if he else None,'heldSidePredictions':len(sideH),'heldSideTrueObservable':sum(sum(n.startswith(('C2','C3'))for n in q)for q in held),'heldSideMeanPx':float(np.mean(sideH))if sideH else None,'byMarker':by,'heldDetails':he,'fitSeconds':data['runtimeSeconds']}
def board(obs,rgb,met):
 W,H=250,273;im=Image.new('RGB',(4*W,3*H+65),(246,244,241));d=ImageDraw.Draw(im);font=ImageFont.truetype('DejaVuSans.ttf',14);sm=ImageFont.truetype('DejaVuSans.ttf',11)
 d.text((8,4),'Actual Ayaka held: prior eight, generic +2, targeted +2 (same stable source marks)',fill='black',font=font)
 d.text((8,24),'Blue true currently visible side landmark · green frozen side prediction. No mesh fit.',fill='black',font=sm)
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[i])
  for j,m in enumerate(met):
   ar=src.copy();dr=ImageDraw.Draw(ar)
   for n,(x,y)in obs[i].items():
    if n.startswith(('C2','C3')):dr.ellipse((x-7,y-7,x+7,y+7),outline=(0,120,245),width=3)
   for q in m['heldDetails']:
    if q['view']==i and q['side']:
     x,y=q['projectedXY'];dr.ellipse((x-4,y-4,x+4,y+4),fill=(0,225,80),outline=(0,100,0))
   d.text((i*W+4,65+j*H),f'{ang[0]}°/{ang[1]}° '+m['method'],fill='black',font=sm);im.paste(ar.resize((W,W)),(i*W,65+j*H+18))
 im.save(D/'evaluation/held-targeted-side-private.jpg',quality=91)
def main():
 base,gg,tt=verify()
 # Only after freeze read real actual source marker positions and new held rays.
 sys.path.insert(0,str(PREV))
 from source_oracle import source,render
 from marker_capture import initial,selected,source_oracle_observe
 from photometry import camera,SIZE,SC
 P,F,I,A,stats=source();ann=json.loads((PREV/'annotation/marks.json').read_text());B,status=selected(P,F,I,ann,initial(P,F,I));assert len(B)==16
 obs=[];rgb=[]
 for ang in HELD:
  vi,im=render(P,F,I,camera(*ang));rgb.append(im);obs.append(source_oracle_observe(P,F,I,B,ang,vi))
 b,g,t=[summarize(n,q,B,obs,camera,SIZE,SC)for n,q in zip(['B8','G10','T10'],[base,gg,tt])]
 gate={'sideCoverage':t['sideAccepted']>=5,'sideBalance':min(t['acceptedByComponent'][2:])>=2,'sideGainVsGeneric':t['sideAccepted']>=g['sideAccepted']+2,'globalNoCountRegression':t['accepted']>=b['accepted'],'actualSide3D':t['trueSideRmsMm'] is not None and t['trueSideRmsMm']<=1. and t['trueSideP95Mm']<=1.5,'actualSideHeld':t['heldSideMeanPx'] is not None and t['heldSideMeanPx']<=1.5,'global3DNoRegression':t['trueRmsMm'] is not None and g['trueRmsMm'] is not None and t['trueRmsMm']<=g['trueRmsMm']+.3,'globalHeldNoRegression':t['heldMeanPx'] is not None and g['heldMeanPx'] is not None and t['heldMeanPx']<=g['heldMeanPx']+.5}
 out={'actualSource':stats,'sourceAssistedOracle':True,'scope':'fixed original visible marker roster, fresh held. 8 versus matched 10 camera acquisition','methods':[b,g,t],'gate':gate,'passed':all(gate.values())}
 (D/'evaluation/receipt.json').write_text(json.dumps(out,indent=1,allow_nan=False));board(obs,rgb,[b,g,t])
 for m in [b,g,t]:print({k:v for k,v in m.items()if k not in ['byMarker','heldDetails']})
 print('gate',gate,'pass',out['passed'])
if __name__=='__main__':main()
