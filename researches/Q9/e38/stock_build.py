import json,base64,sys,numpy as np
from pathlib import Path
from mapped_motion import Source,D
s=Source();e=json.loads((D/'evaluation-result.json').read_text());p=json.loads((D/'private-stock-expected.json').read_text());enc=lambda x:base64.b64encode(x).decode()
states=[]
for j,r in enumerate(e['states']):
 z=p[str(j)];states.append({'clip':r['clip'],'time':r['time'],'kind':r['phase'],'expected':{a:{n:{'ids':q['ids'],'P':enc(np.ascontiguousarray(q['P'],'<f4').tobytes())}for n,q in x.items()}for a,x in z.items()}})
cfg={'assets':{k:enc((D/('private-'+k+'.glb')).read_bytes())for k in ('A','B')},'meshes':{n:s.g.nodes[i]['mesh']for n,i,p,J,W in s.actual_owners()},'states':states,'center':e['actual_fixed_camera']['center'],'span':e['actual_fixed_camera']['span'],'board':[{'name':n,'clip':r['clip'],'time':r['time'],'static':enc((D/r['path']).read_bytes())}for n,r in e['source_native_stock_snapshots'].items()]}
Path(sys.argv[1]).joinpath('page.html').write_text('<!doctype html><meta charset="utf-8"><script>window.CFG='+json.dumps(cfg,separators=(',',':'))+'</script><script type="module">'+(D/'stock-bundle.js').read_text()+'</script>')
