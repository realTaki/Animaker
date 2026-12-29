import sys,numpy as np,json
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'))
from posed_glb import PosedGLB
b=PosedGLB(R/'private/B.glb');c=PosedGLB(D/'private/C.glb');r={}
for (i,j,n,p),(i2,j2,n2,q) in zip(b.surfaces(),c.surfaces()):
 assert n==n2;attrs={s:bool(np.array_equal(b.array(v),c.array(q['attributes'][s])))for s,v in p['attributes'].items()}
 tar=[]
 for t,u in zip(p['targets'],q['targets']):
  o={v:int(np.count_nonzero(np.any(b.array(a)!=c.array(u[v]),axis=1)))for v,a in t.items()};tar.append(o)
 r[n]={'neutral_attrs_exact':attrs,'index_exact':bool(np.array_equal(b.array(p['indices']),c.array(q['indices']))),'changed_render_morph_rows':tar}
r['nodes_exact']=b.doc['nodes']==c.doc['nodes'];r['skin_metadata_exact']=b.doc['skins']==c.doc['skins'];r['animations_metadata_exact']=b.doc['animations']==c.doc['animations'];r['inverse_bind_exact']=bool(np.array_equal(b.array(b.doc['skins'][0]['inverseBindMatrices']),c.array(c.doc['skins'][0]['inverseBindMatrices'])))
print(json.dumps(r,indent=2)+'\n')
