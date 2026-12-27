"""Hidden scoring only, refuses to evaluate unless both candidate and input hashes frozen."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.optimize import linear_sum_assignment
from photometry import SIZE,SC,TRAIN,HELD,render,color,camera
from correspondence import ROWS,project,YS
D=Path(__file__).parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_frozen():
 f=json.loads((D/'candidate-freeze.json').read_text())
 assert all(sha(D/k)==v for k,v in f['files'].items())
 assert not list((D/'evaluation').iterdir())
 return [json.loads((D/f'candidate/{k}.json').read_text()) for k in ['A','B']]
def source_clip():
 # Independent explicit clipping AFTER FROZEN. Only evaluator reads source geometry.
 sys.path.insert(0,str(D.parent/'q3-real-v1'))
 from raster import private_local
 p,f=private_local(D.parent/'private-tail-source.npz')
 v=[];g=[];d={};plane=-.08
 def add(x):
  key=tuple(np.round(x,10))
  if key not in d:d[key]=len(v);v.append(x)
  return d[key]
 for face in f:
  t=p[face];poly=[]
  for i in range(3):
   a,b=t[i],t[(i+1)%3];da,db=plane-a[1],plane-b[1]
   if da>=0:poly.append(a)
   if da*db<0:
    q=a+da/(da-db)*(b-a);q[1]=plane;poly.append(q)
  for j in range(1,len(poly)-1):
   w=np.array([poly[0],poly[j],poly[j+1]])
   if np.linalg.norm(np.cross(w[1]-w[0],w[2]-w[0]))>1e-11:
    t=list(map(add,w))
    if len(set(t))==3:g.append(t)
 v=np.array(v);v[:,1]+=.16;g=np.array(g,np.int32)
 e=np.concatenate([g[:,[0,1]],g[:,[1,2]],g[:,[2,0]]]);a=csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v)))
 n,id=connected_components(a,directed=False);assert n==4
 return v,g,id
def true_rasters(v,f,id):
 zall=[];mall=[];rgb=[];vis=[]
 for i,ang in enumerate(TRAIN+HELD):
  cam=camera(*ang);m,z,n=render(v,f,cam)
  zs=[];ms=[]
  for label in range(4):
   mask,depth,_=render(v,f[id[f[:,0]]==label],cam);zs.append(depth);ms.append(mask)
  zs=np.array(zs);ms=np.array(ms)
  assert np.array_equal(ms.any(0),m) and np.array_equal(zs.max(0),z)
  visible=zs.argmax(0).astype(int);visible[~m]=-1
  if i<len(TRAIN):
   assert np.array_equal(np.asarray(Image.open(D/f'train/mask-{i:02}.png'))>0,m)
   assert np.array_equal(np.asarray(Image.open(D/f'train/rgb-{i:02}.png')),color(m,n,[-.45,.65,.85]))
  mall.append(ms);vis.append(visible);rgb.append(color(m,n,[-.45,.65,.85]))
 return np.array(mall),np.array(vis),rgb
def train_actual(c,vis):
 y,x=c['row'],c['x'];row=vis[c['view'],y];id=int(row[x])
 if id<0:
  around=row[max(0,x-1):min(SIZE,x+2)];cand=set(int(k)for k in around if k>=0)
  if len(cand)==1:id=cand.pop()
 return id
def score(k,data,ms,vis):
 labs=data['labels'];n=len(labs);lookup=np.zeros((n,4),int)
 for c in data['claims']:
  if c['row'] in ROWS[:2]:
   t=train_actual(c,vis)
   if t>=0:lookup[labs.index(c['label']),t]+=1
 a,b=linear_sum_assignment(-lookup);mapping={labs[i]:int(j)for i,j in zip(a,b) if lookup[i,j]>0}
 eligible=set((v,y,t)for v in range(6)for y in ROWS[2:]for t in range(4) if np.sum(vis[v,y]==t)>=3)
 claimed=[];correct=set();wrong=0;duplicate=0;unmapped=0
 for c in data['claims']:
  if c['row'] not in ROWS[2:]:continue
  actual=train_actual(c,vis);expected=mapping.get(c['label']);key=(c['view'],c['row'],actual)
  reason='correct'
  if expected is None:reason='unmapped';unmapped+=1
  elif actual!=expected:reason='wrong-label-or-off-mask';wrong+=1
  elif key not in eligible:reason='ineligible-small';wrong+=1
  elif key in correct:reason='duplicate';duplicate+=1
  else:correct.add(key)
  claimed.append({**c,'sourceVisibleID':actual,'expectedID':expected,'outcome':reason})
 precision=len(correct)/len(claimed) if claimed else 0;coverage=len(correct)/len(eligible) if eligible else 0
 hs=[];hh={'correct':0,'wrong':0,'occluded':0,'unmapped':0}
 for pp in data['points']:
  if pp['row'] not in ROWS[2:]:continue
  expected=mapping.get(pp['label']);P=np.array(pp['xyz'])
  for i,ang in enumerate(HELD):
   x,y=np.floor(project(P,camera(*ang))).astype(int);j=len(TRAIN)+i
   if expected is None:reason='unmapped'
   elif x<0 or x>=SIZE or y<0 or y>=SIZE:reason='wrong'
   elif ms[j,expected,y,x]:reason='correct' if vis[j,y,x]==expected else 'occluded'
   elif vis[j,y,x]<0:
    # Neighbor tolerance applies only where exact projection is outside ALL true masks.
    a0,a1=max(0,y-1),min(SIZE,y+2);b0,b1=max(0,x-1),min(SIZE,x+2)
    if np.any(vis[j,a0:a1,b0:b1]==expected):reason='correct'
    elif np.any(ms[j,expected,a0:a1,b0:b1]):reason='occluded'
    else:reason='wrong'
   else:reason='wrong'
   hh[reason]+=1;hs.append({'view':i,'row':pp['row'],'label':pp['label'],'x':int(x),'y':int(y),'outcome':reason})
 denom=hh['correct']+hh['wrong']+hh['unmapped'];nheld=len(hs);potential=4*len(ROWS[2:])*len(HELD)
 observedPoints=len([p for p in data['points']if p['row']in ROWS[2:]])
 # Raw B marks count in primary even if inconsistent or removed. Additional accepted group-only training precision descriptive.
 accepted={(p['label'],p['row']) for p in data['points']}
 subset=[c for c in claimed if (c['label'],c['row']) in accepted]
 counts={t:sum(c['outcome']==t for c in claimed) for t in ['correct','wrong-label-or-off-mask','ineligible-small','duplicate','unmapped']}
 return dict(method=k,mapping=mapping,mappingSupport=lookup.tolist(),declaredRoots=data['rootCount'],eligible=len(eligible),claimed=len(claimed),correct=len(correct),wrong=wrong,unmapped=unmapped,duplicate=duplicate,counts=counts,precision=precision,coverage=coverage,abstainedEligible=len(eligible)-len(correct),triangulatedQueryGroups=observedPoints,possibleQueryGroups=36,acceptedRawMarks=len(subset),acceptedGroupRawPrecision=sum(c['outcome']=='correct'for c in subset)/len(subset)if subset else 0,held=hh,heldPrecision=hh['correct']/denom if denom else 0,heldUnmappedRate=hh['unmapped']/nheld if nheld else 1,heldPredictions=nheld,heldPotential=potential,heldCorrectOfAllPotential=hh['correct']/potential,trainingDetails=claimed,heldDetails=hs)
def board(scores,rgb):
 font=ImageFont.truetype('DejaVuSans.ttf',15);small=ImageFont.truetype('DejaVuSans.ttf',11)
 # Each column held true source; separate A/B projected sparse observations on same registered source, no model.
 W,H=260,280
 im=Image.new('RGB',(4*W,3*H+60),(246,244,241));dr=ImageDraw.Draw(im)
 dr.text((8,4),'Actual held RGB; A mask-only vs B manually marked correspondence (no mesh fit)',fill='black',font=font)
 dr.text((8,24),'Green=correct visible ID, red=incorrect, yellow=occluded, gray=unmapped. Points are frozen projections.',fill='black',font=small)
 cs={'correct':(0,210,80),'wrong':(231,35,42),'occluded':(245,178,0),'unmapped':(110,110,110)}
 for i,ang in enumerate(HELD):
  src=Image.fromarray(rgb[len(TRAIN)+i])
  for j in range(3):
   arr=src.copy();d=ImageDraw.Draw(arr)
   if j:
    for q in scores[j-1]['heldDetails']:
     if q['view']!=i:continue
     x,y=q['x'],q['y'];c=cs[q['outcome']]
     d.ellipse((x-4,y-4,x+4,y+4),fill=c,outline='black',width=1)
   im.paste(arr.resize((W,W)),(i*W,60+j*H+18))
   dr.text((i*W+5,60+j*H),f'{ang[0]}°/{ang[1]}° '+(['source','A','B'][j]),fill='black',font=small)
 im.save(D/'evaluation/held-correspondence-private.jpg',quality=91)
def main():
 aa,bb=load_frozen();v,f,id=source_clip();masks,visible,rgb=true_rasters(v,f,id)
 scores=[score('A',aa,masks,visible),score('B',bb,masks,visible)]
 a,b=scores
 gate={'primaryPrecision':b['precision']>=.9,'primaryCoverage':b['coverage']>=.65,'fourMapped':len(b['mapping'])==4 and b['declaredRoots']==4,'relative':(b['precision']>=a['precision']+.05 or b['coverage']>=a['coverage']+.10) and b['precision']>=a['precision']-.02,'heldPrecision':b['heldPrecision']>=.85,'heldUnmapped':b['heldUnmappedRate']<=.20}
 data={'actualSource':{'vertices':len(v),'triangles':len(f),'components':len(set(id))},'gate':gate,'passed':all(gate.values()),'methods':scores,'effort':{'startedUpperBound':bb['manualStartedUTCUpperBound'],'finished':bb['manualFinishedUTC'],'allRawClaims':len(bb['claims'])},'scope':'actual visible connected component ID proxy; known four root prior; no mesh fit; held evaluates frozen points only'}
 (D/'evaluation/receipt.json').write_text(json.dumps(data,indent=1,allow_nan=False));board(scores,rgb)
 for s in scores:print({k:v for k,v in s.items()if k not in ['trainingDetails','heldDetails','mappingSupport']})
 print('gate',gate,'passed',data['passed'])
if __name__=='__main__':main()
