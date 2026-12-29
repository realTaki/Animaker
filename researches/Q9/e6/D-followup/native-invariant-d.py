import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
c=PosedGLB(R/'C-followup/private/C.glb');d=PosedGLB(D/'private/D.glb');r={}
for (_,_,n,p),(_,_,n2,q)in zip(c.surfaces(),d.surfaces()):
 assert n==n2;attrs={k:bool(np.array_equal(c.array(a),d.array(q['attributes'][k])))for k,a in p['attributes'].items()};tar=[]
 for a,b in zip(p['targets'],q['targets']):
  tar.append({k:int(np.count_nonzero(np.any(c.array(v)!=d.array(b[k]),axis=1)))for k,v in a.items()})
 r[n]={'neutral_attrs_exact':attrs,'index_exact':bool(np.array_equal(c.array(p['indices']),d.array(q['indices']))),'changed_render_morph_rows':tar}
r['nodes_exact']=c.doc['nodes']==d.doc['nodes'];r['skin_exact']=c.doc['skins']==d.doc['skins'];r['animation_metadata_exact']=c.doc['animations']==d.doc['animations'];r['inverse_bind_exact']=bool(np.array_equal(c.array(c.doc['skins'][0]['inverseBindMatrices']),d.array(d.doc['skins'][0]['inverseBindMatrices'])))
r['native_animation_accessors_exact']=all(np.array_equal(c.array(x[a]),d.array(y[a]))for cc,dd in zip(c.doc['animations'],d.doc['animations'])for x,y in zip(cc['samplers'],dd['samplers'])for a in ('input','output'))
(D/'native-invariant-d.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
