"""Hidden actual source held projection and geometry cross-section membership only after freeze."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from scipy.optimize import linear_sum_assignment
from photometry import SIZE,SC,TRAIN,HELD,camera
from anonymous import ROWS,YS,project
from fit import records,valid_dirs,observations
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 f=json.loads((D/'candidate-freeze.json').read_text())
 assert all(sha(D/k)==v for k,v in f['files'].items()) and not list((D/'evaluation').iterdir())
 return [json.loads((D/f'candidate/{k}.json').read_text())for k in 'ABC']
def actual_surface_section(P,F,k,y,ids,point):
 # Exact horizontal plane intersection with component triangles; join segment endpoint keys at 1e-8m.
 T=P[F[ids[F[:,0]]==k]]
 seg={}
 for t in T:
  h=t[:,1]-y
  if np.all(h>0) or np.all(h<0):continue
  if np.any(np.abs(h)<1e-12):
   return {'state':'unscorable','reason':'plane-hits-source-vertex'}
  q=[]
  for i in range(3):
   j=(i+1)%3;a,b=h[i],h[j]
   if a*b<0:q.append((t[i]+a/(a-b)*(t[j]-t[i]))[[0,2]])
  if len(q)==2:
   a,b=q
   if np.linalg.norm(a-b)<1e-12:continue
   ka,kb=tuple(np.rint(a/1e-8).astype(int)),tuple(np.rint(b/1e-8).astype(int));key=tuple(sorted((ka,kb)))
   seg[key]=[a,b]
 if not seg:return {'state':'absent','reason':'no-actual-section'}
 deg={}
 for a,b in seg:
  deg[a]=deg.get(a,0)+1;deg[b]=deg.get(b,0)+1
 if any(d!=2 for d in deg.values()) or len(seg)<3:return {'state':'unscorable','reason':'nonclosed-section','edges':len(seg),'badDegree':sum(d!=2 for d in deg.values())}
 S=np.array(list(seg.values()));a,b=S[:,0],S[:,1];w=b-a;p=np.array(point)[[0,2]];v=p-a;t=np.clip(np.einsum('ij,ij->i',v,w)/np.einsum('ij,ij->i',w,w),0,1)
 distance=float(np.min(np.linalg.norm(v-t[:,None]*w,axis=1)))
 # even-odd ray across all closed loops; horizontal edges skipped, boundary separate.
 sel=(a[:,1]>p[1])!=(b[:,1]>p[1]);a1,b1=a[sel],b[sel];cross=a1[:,0]+(p[1]-a1[:,1])*(b1[:,0]-a1[:,0])/(b1[:,1]-a1[:,1])
 inside=bool(np.count_nonzero(cross>p[0])%2)
 return {'state':'inside' if inside else ('near' if distance<=.001 else 'outside'),'distanceMm':distance*1000,'edges':len(seg)}
def mapping_for(a,labels):
 support=np.zeros((len(a['labels']),4),int)
 for q in a['claims']:
  if q['row'] not in ROWS[:2]:continue
  t=int(labels[q['view'],q['row'],q['x']])
  if t<4:support[a['labels'].index(q['label']),t]+=1
 x,y=linear_sum_assignment(-support)
 return {a['labels'][i]:int(j) for i,j in zip(x,y) if support[i,j]>0},support.tolist()
def metrics(name,data,P,F,ids,oracle,cams,heldM,heldID):
 mapping,support=mapping_for(data,oracle) if name=='A' else ({f'C{i}':i for i in range(4)},None)
 eligible=set((k,r)for k in range(4)for r in ROWS[2:] if valid_dirs(cams,[i for i,x in records(oracle,k,r)]))
 pts=[p for p in data['points']if p['row'] in ROWS[2:]]
 accepted=set();ineligible=0;geom=[];held=[];hh={'correct':0,'wrong':0,'occluded':0,'unmapped':0}
 for p in pts:
  k=mapping.get(p['label']);r=p['row'];xyz=p['xyz']
  if (k,r) in eligible:accepted.add((k,r))
  else:ineligible+=1
  g={'state':'unmapped'}if k is None else actual_surface_section(P,F,k,YS[r],ids,xyz)
  geom.append({**g,'label':p['label'],'row':r,'mapped':k})
  for i,ang in enumerate(HELD):
   x,y=np.floor(project(xyz,camera(*ang))).astype(int)
   if k is None:status='unmapped'
   elif x<0 or y<0 or x>=SIZE or y>=SIZE:status='wrong'
   elif heldM[i,k,y,x]:status='correct'if heldID[i,y,x]==k else 'occluded'
   elif heldID[i,y,x]==4:
    a,b=max(0,y-1),min(SIZE,y+2);c,d=max(0,x-1),min(SIZE,x+2)
    if np.any(heldID[i,a:b,c:d]==k):status='correct'
    elif np.any(heldM[i,k,a:b,c:d]):status='occluded'
    else:status='wrong'
   else:status='wrong'
   hh[status]+=1;held.append({'view':i,'row':r,'label':p['label'],'x':int(x),'y':int(y),'outcome':status})
 counts={k:sum(g['state']==k for g in geom)for k in ['inside','near','outside','absent','unscorable','unmapped']}
 denom=len(geom)-counts['unscorable']
 geomPrecision=(counts['inside']+counts['near'])/denom if denom else 0
 hdenom=hh['correct']+hh['wrong']+hh['unmapped']
 return dict(method=name,mapping=mapping,rootSupport=support,eligible=len(eligible),eligibleLabels=sorted(set(k for k,r in eligible)),acceptedEligible=len(accepted),acceptedLabels=sorted(set(k for k,r in accepted)),ineligible=ineligible,acceptedPoints=len(pts),coverage=len(accepted)/len(eligible)if eligible else 0,allPotentialCoverage=len(accepted)/36,geometryCounts=counts,geometrySupport=geomPrecision,geometryEvaluable=denom,geometryUnscorableRate=counts['unscorable']/len(geom)if geom else 1,held=hh,heldPrecision=hh['correct']/hdenom if hdenom else 0,heldUnmappedRate=hh['unmapped']/len(held)if held else 1,heldPredictions=len(held),heldCorrectOfAllPotential=hh['correct']/144,geometryDetails=geom,heldDetails=held,runtimeSeconds=data['runtimeSeconds'])
def board(met,rgb,ids):
 W,H=245,265;font=ImageFont.truetype('DejaVuSans.ttf',14);sm=ImageFont.truetype('DejaVuSans.ttf',11)
 im=Image.new('RGB',(4*W,4*H+53),(246,244,241));dr=ImageDraw.Draw(im)
 dr.text((8,3),'Actual held source + sparse predicted branch points. B/C training labels are oracle-assisted.',font=font,fill='black')
 dr.text((8,23),'Green=correct visible ID; red=wrong; yellow=occluded; gray=unmapped. No mesh fit.',font=sm,fill='black')
 cs={'correct':(0,210,80),'wrong':(231,35,42),'occluded':(245,178,0),'unmapped':(110,110,110)}
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[i])
  for j in range(4):
   arr=src.copy();d=ImageDraw.Draw(arr)
   if j:
    for q in met[j-1]['heldDetails']:
     if q['view']==i:
      x,y=q['x'],q['y'];d.ellipse((x-3,y-3,x+3,y+3),fill=cs[q['outcome']],outline='black')
   dr.text((i*W+5,53+j*H),f'{ang[0]}°/{ang[1]}° '+(['source','A','B','C'][j]),fill='black',font=sm)
   im.paste(arr.resize((W,W)),(i*W,53+j*H+18))
 im.save(D/'evaluation/held-oracle-private.jpg',quality=91)
def main():
 aa,bb,cc=verify()
 # Source geometry loading only after freeze verified.
 from capture import P,F,clip,visible,PALETTE
 v,f,id=clip(P,F)
 cams,masks,oracle=observations()
 for i,ang in enumerate(TRAIN):
  m,vi,_,rgb=visible(v,f,id,ang);assert np.array_equal(m,masks[i]) and np.array_equal(vi,oracle[i]) and np.array_equal(rgb,np.asarray(Image.open(D/f'train/rgb-{i:02}.png')))
 held=[visible(v,f,id,a)for a in HELD];hm=np.stack([h[2] for h in held]);hi=np.stack([h[1]for h in held])
 met=[metrics(k,d,v,f,id,oracle,cams,hm,hi)for k,d in zip('ABC',[aa,bb,cc])]
 a,b,c=met
 gate={'eligibleCoverage':c['coverage']>=.65,'allEligibleLabels':c['eligibleLabels']==c['acceptedLabels'] and c['ineligible']==0,'actualSectionSupport':c['geometrySupport']>=.85,'sectionUnscorable':c['geometryUnscorableRate']<=.1,'heldPrecision':c['heldPrecision']>=.9,'heldUnmapped':c['heldUnmappedRate']<=.2,'relative':b['geometryEvaluable']>0 and c['geometryEvaluable']>0 and b['heldPredictions']>0 and c['coverage']>=b['coverage']+.15 and c['geometrySupport']>=b['geometrySupport']-.05 and c['heldPrecision']>=b['heldPrecision']-.05}
 result={'actualSource':{'vertices':len(v),'triangles':len(f),'components':len(set(id))},'visibleOracleAssisted':True,'methods':met,'gate':gate,'passed':all(gate.values())}
 (D/'evaluation/receipt.json').write_text(json.dumps(result,indent=1,allow_nan=False));board(met,[h[3]for h in held],hi)
 for m in met:print({k:v for k,v in m.items()if k not in ['geometryDetails','heldDetails','rootSupport']})
 print('gate',gate,'pass',result['passed'])
if __name__=='__main__':main()
