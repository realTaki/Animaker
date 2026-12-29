"""Native original PosedGLB direct candidate-only movement reader; never needs target clip poses."""
from pathlib import Path
import sys
import numpy as np
C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,Part
def parts_from_moves(g,moved):
 place=g.world(moved=moved);out=[]
 for n,_,name,p in g.surfaces():
    node,at=g.nodes[n],p['attributes'];v=g.array(at['POSITION']).astype(float);tri=g.triangles(name,p)
    nm=len(g.morph_names(n));weights=np.zeros(nm);old=moved.get((n,'weights'),node.get('weights',g.doc['meshes'][node['mesh']].get('weights',())))
    weights[:len(old)]=old
    for w,target in zip(weights,p.get('targets',())):
      if w and 'POSITION'in target:v=v+w*g.array(target['POSITION'])
    if 'skin'in node:v=g._skinned(node,at,v,place)
    else:
      v=v@place[n][:3,:3].T+place[n][:3,3]
      if np.linalg.det(place[n][:3,:3])<0:tri=tri[:,::-1]
    mat=g.doc['materials'][p['material']]if 'material'in p else {}
    out.append(Part(name,v,tri,bool(mat.get('doubleSided'))))
 return out
