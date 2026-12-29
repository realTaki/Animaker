"""Existing previously sealed actual Q9/e34 native sparse GLB; no new candidate."""
import json,hashlib,sys,base64,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'));from posed_glb import PosedGLB
p=Path('${ANIMAKE_Q9_E34_ORIGINAL_STUDY}/private-B.glb');assert hashlib.sha256(p.read_bytes()).hexdigest()=='f46100f00546d157d36f639b4edfeca2be05b430cc55e53bd20c4d1cfab68b9f'
g=PosedGLB(p);i,k,n,q=next(x for x in g.surfaces()if x[2]=='Torso/0');assert len(q['targets'])==160 and all('sparse'in g.doc['accessors'][a]for t in q['targets']for a in t.values())
sha=lambda a:hashlib.sha256(np.ascontiguousarray(a,'<f4').tobytes()).hexdigest()
cfg={'asset':base64.b64encode(p.read_bytes()).decode(),'mesh':g.nodes[i]['mesh'],'expected':{key.lower():[sha(g.array(t[key]))for t in q['targets']]for key in ('POSITION','NORMAL')}}
(D/'prior-sparse-runtime-expected.json').write_text(json.dumps({'source_existing_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_already_sealed_Q9_e34':True,'expected':cfg['expected']},indent=2)+'\n')
Path(sys.argv[1]).joinpath('page.html').write_text('<!doctype html><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'prior-bundle.js').read_text()+'</script>')
