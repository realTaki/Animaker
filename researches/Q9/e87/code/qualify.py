"""Source-only actual native pose custody and fixed canonical source reference witnesses; no A/B candidate or timing."""
from source import *
from strict_crossing_gate import exact
import time
out=D/'source-private';out.mkdir(exist_ok=False);begin=time.monotonic();rows={}
for k,b,src,meta,F,ps in source_blocks():
 fd=out/k;fd.mkdir();fp=fd/'F.npy';np.save(fp,F,allow_pickle=False);states=[];ch=[]
 for i,(t,p)in enumerate(zip(b['times'],ps)):
  f=fd/f'P-{i:02d}.npy';np.save(f,p,allow_pickle=False)
  z={'index':i,'timeS':t,'sourceRawPSHA':ah(p),'sourceRawPFileSHA':hf(f),'sourceRawNativeDegenerateCount':int(len(degenerate(p,F)))}
  if i:
   u,c=changed_face(ps[i-1],p,F);z.update({'bitChangedV':int(u.sum()),'bitChangedT':int(c.sum()),'bitChangedFaceSHA':ah(c)});ch.append(int(c.sum()))
  states.append(z)
 # Fixed source canonical independent exact audit only at predeclared original native states.
 labels={};pr=[]
 for i in b['canonicalIndices']:
  t0=time.monotonic();z=exact(ps[i],F,np.ones(len(F),bool));p=fd/f'canonical-{i:02d}.npy';np.save(p,z,allow_pickle=False);pr.append(set(map(tuple,z.tolist())))
  labels[str(i)]={'actualCanonicalPairFileSHA':hf(p),'actualCanonicalPairArraySHA':ah(z),'actualOriginalStrictPairs':len(z),'canonicalSeconds':time.monotonic()-t0}
  print(k,'source canonical',i,len(z),labels[str(i)]['canonicalSeconds'],flush=True)
 row={'actualSource':src,'actualOriginalPartRoster':meta,'actualNativeVT':[len(ps[0]),len(F)],'actualRawFaceIdentitySHA':ah(F),'actualRawFaceFileSHA':hf(fp),'states':states,'actualCanonicalSourceWitnesses':labels,'actualCanonicalSourceGainedPairs':len(pr[1]-pr[0]),'actualCanonicalSourceLostPairs':len(pr[0]-pr[1]),'actualKnownChangedFaceFractionMeanTransitions':float(np.mean(ch)/len(F)),'actualTransitionsWithChange':sum(int(v>0)for v in ch),'actualTransitionsNoChange':sum(int(v==0)for v in ch)}
 row['sourceQualified']=len(states)>=8 and row['actualTransitionsWithChange']>=2 and row['actualKnownChangedFaceFractionMeanTransitions']<=.5 and row['actualCanonicalSourceGainedPairs']+row['actualCanonicalSourceLostPairs']>0
 rows[k]=row;print(k,'actual source fractions mean',row['actualKnownChangedFaceFractionMeanTransitions'],'native gained/lost',row['actualCanonicalSourceGainedPairs'],row['actualCanonicalSourceLostPairs'],'qual',row['sourceQualified'],flush=True)
r={'actualSourceCases':rows,'qualificationOnlyNoAB':True,'allBlocksQualified':all(x['sourceQualified']for x in rows.values()),'scope':'Actual fixed known original source poses and canonical source reference labels at predeclared original states only. No timing comparison or incremental candidate. Native source original stable raw face indices; no topology edits or runtime/swept safety claim. Prior source same clips seen in earlier other experiments, known-source algorithmic QA.','elapsedS':time.monotonic()-begin}
wr(D/'source-qualification.json',r);print('source qualification',hf(D/'source-qualification.json'),r['allBlocksQualified'],flush=True)
