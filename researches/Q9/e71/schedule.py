"""Exact new rational interval schedule and split, no source pose accessed."""
from source import *
from fractions import Fraction
def roster():
 x=cfg()['schedule'];n=x['nIntervals'];a=x['endpointStartUnits'];step=x['endpointStepUnits'];den=x['endpointUnitDenominator'];fr=x['intermediateFractionNumerators'];fd=x['intermediateFractionDenominator']
 result=[]
 old={Fraction(i,32)for i in range(65)};dev=set(x['developmentIntervalIDs']);held=set(x['heldIntervalIDs']);assert not (dev&held)and dev|held==set(range(n))
 for i in range(n):
  lo=Fraction(a+i*step,den);hi=Fraction(a+(i+1)*step,den);mid=[lo+(hi-lo)*Fraction(k,fd)for k in fr];assert 0<lo<min(mid)<max(mid)<hi<1 and not any(x in old for x in [lo,hi,*mid])
  result.append({'id':i,'split':'development'if i in dev else 'held','endpointsSeconds':[float(lo),float(hi)],'actualIntermediateSeconds':[float(t)for t in mid],'exactEndpointFractions':[str(lo),str(hi)],'exactIntermediateFractions':[str(t)for t in mid]})
 return result
if __name__=='__main__':
 p=D/'locked-schedule.json'
 with p.open('x')as f:json.dump({'scope':'New actual native exact rational schedule vs previous e44 old i/32; no original source poses accessed. Fixed source endpoints given to proxy; held native intermediate times never read until proxy freeze.','actualSourceConfigSHA256':S(D/'config.json'),'intervals':roster()},f,indent=2);f.write('\n')
 print('schedule',S(p))
