"""After-qualification independent actual 3D Moller-Trumbore ray witness, no held source."""
from source import *
from math import isfinite
q=json.load(open(D/'qualification.json'));c=cfg();O=D/'private-source-qualification';x=np.load(O/'source-qualification.npz');assert S(O/'source-qualification.npz')==q['actualSourcePrivateQualificationSHA256']
yes=np.flatnonzero(x['actualEligibleB']);rest=np.flatnonzero(x['actualEligibleA']&~x['actualEligibleB']);samples={'multi':yes[[0,len(yes)//2,-1]],'restOnly':rest[[0,len(rest)//2,-1]]}
rows=[]
for ca in c['trainPoses']:
 p=O/ca['id'];f=np.fromfile(p/'bodytri.bin','<f8').reshape(-1,3,3);g=np.fromfile(p/'gartri.bin','<f8').reshape(-1,3,3);w=np.fromfile(p/'witness.bin','<i4').reshape(-1,3);s=np.fromfile(p/'min-clearance.bin','<f8')
 for group,ids in samples.items():
  for k in ids:
   ci,si,gi=w[k];assert ci>=0 and si>=0
   origin=np.asarray(c['barycentricSamples'][si])@f[k];d=axes(*q['actualTrainingDirections'][ci])[2];a,b,c0=g.transpose(1,0,2);e=b-a;v=c0-a;h=np.cross(d,v);det=(e*h).sum(1);valid=np.abs(det)>=1e-14;inv=np.divide(1.,det,out=np.zeros_like(det),where=valid);t=origin-a;u=(t*h).sum(1)*inv;cross=np.cross(t,e);vv=(cross*d).sum(1)*inv;dist=(cross*v).sum(1)*inv;good=valid&(u>=-1e-9)&(vv>=-1e-9)&(u+vv<=1+1e-9);isect=np.flatnonzero(good)
   if len(isect): j=int(isect[np.argmax(dist[isect])]);score=float(dist[j]);err=float(abs(score-s[k]));match=bool(np.isfinite(s[k])and err<1e-9)
   else:j=-1;score=None;err=None;match=bool(np.isneginf(s[k]))
   assert match,(ca,k,gi,j,score,s[k]);rows.append({'actualDevPose':ca['id'],'group':group,'actualSourceFaceID':int(k),'actualWitnessDirectionIndex':int(ci),'actualBarycentricStationIndex':int(si),'actualExactProjectedCoverFace':int(gi),'actualIndependent3DRayCoverFace':j,'actualIndependentSignedClearanceM':score,'actualDifferenceM':err,'actualMatch':match})
out={'scope':'Independent brute source triangle 3D ray/triangle intersections at original C++ selected min/failed witness; 6 fixed original face IDs across 4 existing dev poses only, after qualifier; no candidate/held or change to score.','actualQualificationSHA256':S(D/'qualification.json'),'actualMatchedWitnessCount':len(rows),'actualMaxAbsoluteClearanceDiffM':max((r['actualDifferenceM']or 0) for r in rows),'actualRows':rows}
(D/'independent-rays.json').write_text(json.dumps(out,indent=2)+'\n');print(out['actualMatchedWitnessCount'],out['actualMaxAbsoluteClearanceDiffM'])
