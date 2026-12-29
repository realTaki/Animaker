"""Ordinary character body/clothing evaluation only: no accessory test.
Retain all original native owners/rig in exported source; only these physical
domains are evaluated individually."""
from compose_native import *
BODY=('Torso/0','Legs/0','Coat/0')
def body_parts_from_moved(g,moved):
    place=g.world(moved=moved);out={}
    for i,_,name,p in g.surfaces():
      if name not in BODY:continue
      node=g.nodes[i];at=p['attributes'];v=g.array(at['POSITION']).astype(float);tri=g.triangles(name,p)
      names=g.morph_names(i);weights=np.zeros(len(names));w=moved.get((i,'weights'),node.get('weights',g.doc['meshes'][node['mesh']].get('weights',())));weights[:len(w)]=w
      for u,target in zip(weights,p.get('targets',())):
        if u and 'POSITION'in target:v=v+u*g.array(target['POSITION'])
      if 'skin'in node:v=g._skinned(node,at,v,place)
      else:
        v=v@place[i][:3,:3].T+place[i][:3,3]
        if np.linalg.det(place[i][:3,:3])<0:tri=tri[:,::-1]
      mat=g.doc['materials'][p['material']]if 'material'in p else {}
      out[name]=Part(name,v,tri,bool(mat.get('doubleSided')))
    assert set(out)==set(BODY)
    return out
