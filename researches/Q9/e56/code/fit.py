"""One 8-state known native candidate bank. A outline only, B same plus ordinary RGB; no author target clip values/P or held."""
from wardrobe import *
import subprocess,time
if __name__=='__main__':
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True)
 src=D/'observations';lock=json.loads((src/'lock.json').read_text());assert lock['eligibleCount']==3 and hfile(src/'native-dictionary-private.npz')==lock['sourceNativeDictionarySHA']
 m=read_cache(src/'native-dictionary-private.npz');out=D/'frozen';out.mkdir(exist_ok=False)
 t=time.monotonic();bank={}
 for s in STATES:
  p=points(m,s);bank[s]={y:render(m,p,y,NTRAIN)[0]for y in TRAIN}
 elapsed=time.monotonic()-t;cases={}
 for k,q in lock['actualObservations'].items():
  if not q['eligible']:continue
  target={}
  for y in TRAIN:
   z=q['actualOrdinaryTrainViews'][str(y)];fn=src/z['file'];assert hfile(fn)==z['SHA'];target[y]=read_rgb(fn)
  a_tol=sum(v['ordinarySilhouetteEdgePixels']for v in q['actualOrdinaryTrainViews'].values())
  b_tol=sum(v['ordinaryChangedCueEdgePixels']for v in q['actualOrdinaryTrainViews'].values())
  rows=[]
  for s,v in bank.items():
   metrics={str(y):loss(v[y],target[y])for y in TRAIN};a=sum(x['silhouetteXOR']for x in metrics.values());rgb=sum(x['ordinaryRGBL1PixelEq']for x in metrics.values())
   rows.append({'state':list(s),'A':a,'B':a+rgb,'RGB':rgb,'perView':metrics})
  amin=min(r['A']for r in rows);bmin=min(r['B']for r in rows);rgbmin=min(r['RGB']for r in rows)
  a_near=[r['state']for r in rows if r['A']<=amin+a_tol]
  b_near=[r['state']for r in rows if r['state']in a_near and r['RGB']<=rgbmin+b_tol]
  result={'candidateBank':rows,'silhouetteOnePixelBudget':a_tol,'ordinaryCueOnePixelBudget':b_tol}
  for arm,near in (('A',a_near),('B',b_near)):
   lo=min(r[arm]for r in rows);exact=[r['state']for r in rows if abs(r[arm]-lo)<=1e-12];sorted_loss=sorted(r[arm]for r in rows)
   rec={'selected':exact[0]if len(exact)==1 else None,'exactMinSet':exact,'practicalNearSet':near,'exactAmbiguityCount':len(exact),'practicalAmbiguityCount':len(near),'runnerUpMargin':float(sorted_loss[1]-sorted_loss[0]),'loss':lo,'requests':len(rows)}
   if rec['selected']is not None:
    p=points(m,rec['selected']);fn=out/f'{k}-{arm}-P.npy';np.save(fn,p);rec['frozenCandidatePSHA']=hfile(fn)
   result[arm]=rec
  cases[k]=result
 wr(out/'freeze.json',{'actualObservationLockSHA':hfile(src/'lock.json'),'protocolSHA':hfile(D/'protocol.md'),'uniqueCandidateStates':len(bank),'actualBankRenders':len(bank)*len(TRAIN),'actualBankRenderSeconds':elapsed,'cases':cases,'targetTruthAndHeldNotRead':True})
 print('candidate freeze',hfile(out/'freeze.json'))
 for k,v in cases.items():print(k,[(arm,v[arm]['exactAmbiguityCount'],v[arm]['practicalAmbiguityCount'],v[arm]['runnerUpMargin'])for arm in ('A','B')])
