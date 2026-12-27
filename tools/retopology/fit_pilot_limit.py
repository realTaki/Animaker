from pathlib import Path
import json,sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.fit.fit_subdivision import fit_limit
from reference.pilot.calibration.rest_binding import load_head
from base.fit.quad_shell import validate
source,cage,out=sys.argv[1:];c=json.loads(Path(cage).read_text());p=np.array(c['vertices'])
locked=set()
for name,loops in c['loops'].items():
 if name.startswith('Orbit') or name.startswith('Oral'):
  for l in loops[2:]:locked.update(l)
  inner=set(loops[-1]);locked.update(i for f in c['faces'] if len(set(f)&inner)>=3 for i in f)
v,m=fit_limit(c,load_head(source),locked,iterations=6,max_step=.0016,ridge=.12,lap=.78)
c['vertices']=v.round(8).tolist();c['limitFit']={'evaluator':'catmull-clark/1','reference':'accepted neutral scalp, same rest coordinates','protected':'globe boundary / oral lining','meanP95P99mm':np.round(np.array(m)*1000,4).tolist()}
Path(out).write_text(json.dumps(c,separators=(',',':'))+'\n');print(validate(c),c['limitFit'],flush=True)
