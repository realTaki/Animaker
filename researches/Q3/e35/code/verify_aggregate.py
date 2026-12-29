"""Independent aggregate readback from frozen scalar/held error arrays, no source render or inference."""
from pathlib import Path
import sys,json,math,numpy as np
D=Path(sys.argv[1]);r=json.loads((D/'result.json').read_text());A=[];B=[];N=0;n=0
for v in r['per_view']:
 z=np.load(D/f'v{v["view"]}-private-errors.npz');ix=z['matched'];assert int(ix.sum())==v['matched_px'];N+=int(ix.sum())
 for a,L in [('A',A),('B',B)]:
  e=z[a+'_error'][ix];L.append(e)
  if len(e):
   st=v['groups']['matched'][a];assert abs(math.fsum(map(float,e))/len(e)-st['mean_deg'])<1e-10
   assert abs(sum(float(x)<=15 for x in e)/len(e)-st['within15_fraction'])<1e-12;n+=2
assert N==r['shared_matched_px'] and N==15028
for a,L in [('A',A),('B',B)]:
 e=np.concatenate(L);x=sorted(map(float,e));n0=len(x);q=.9*(n0-1);i=int(q);p90=x[i]*(1-q+i)+x[i+1]*(q-i)
 st=r['pooled_group_metrics']['matched'][a]
 assert abs(math.fsum(x)/n0-st['mean_deg'])<1e-10 and abs(p90-st['p90_deg'])<1e-10 and abs(sum(v<=15 for v in x)/n0-st['within15_fraction'])<1e-12
 n+=3
print(json.dumps({'independent_aggregate_checks':n,'matched_pixels':N,'pass':True,'no_refit_or_source_capture':True},indent=2))
