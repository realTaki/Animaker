"""Independent scalar readback from sealed private errors; no source or additional fitting."""
from pathlib import Path
import json,sys,math
D=Path(sys.argv[1]);r=json.loads((D/'result.json').read_text());p=json.loads((D/'private-held-values.json').read_text());n=0;pool={'A':[],'B':[]}
for i,z in enumerate(p):
 v=r['piece_rows'][i];assert (z['source'],z['owner'])==(v['source'],v['owner'])
 for a in ('A','B'):
  e=z[a+'_held_error'];pool[a].extend(e);s=v[a]['held'];assert len(e)==s['N'];assert abs(math.fsum(e)/len(e)-s['mean_mm'])<1e-10;assert abs(max(e)-s['max_mm'])<1e-10;n+=2
for a,e in pool.items():
 s=r['metrics'][a]['all'];assert len(e)==274;assert abs(math.fsum(e)/len(e)-s['mean_mm'])<1e-10 and abs(math.sqrt(math.fsum(x*x for x in e)/len(e))-s['RMS_mm'])<1e-10;assert abs(max(e)-s['max_mm'])<1e-10;n+=3
print(json.dumps({'independent_aggregate_checks':n,'actual_held_rows':r['held_rows'],'pass':True,'no_refit_or_native_source_read':True},indent=2))
