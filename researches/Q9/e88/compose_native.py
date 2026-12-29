"""Actual source partial-track native runtime composition, no file edit."""
from pathlib import Path
import sys,numpy as np
D=Path(__file__).resolve().parent;C=Path('ANIMAKE_LOCAL_PATHS/e88/p001');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,Part
S=C/'dist/pilot/anime-pilot-quad.glb';LOW='Run_Loop';UP='Run_Guard'
def source_mask(g):
  k=lambda ch:(ch['target']['node'],ch['target']['path'])
  A={k(ch):ch for ch in g.clip(LOW)['channels']};B={k(ch):ch for ch in g.clip(UP)['channels']}
  assert B.keys()<A.keys();return {j:A[j]for j in A if j not in B},B
def phase(g,t):
    p=g.clip_length(LOW);return float(t%p)
def compose(g,t):
    low,up=source_mask(g);a=g._at_time(LOW,phase(g,t));b=g._at_time(UP,t)
    return {**{k:a[k]for k in low},**b}
def parts_from_moved(g,moved):
    place=g.world(moved=moved);weights={};out={}
    for i in g.shown:
      if 'mesh'not in g.nodes[i]:continue
      node=g.nodes[i];names=g.morph_names(i);w=np.zeros(len(names));v=moved.get((i,'weights'),node.get('weights',g.doc['meshes'][node['mesh']].get('weights',())));w[:len(v)]=v;weights[i]=w
    for i,_,name,p in g.surfaces():
      node=g.nodes[i];at=p['attributes'];v=g.array(at['POSITION']).astype(float);tri=g.triangles(name,p)
      for w,target in zip(weights[i],p.get('targets',())):
        if w and 'POSITION'in target:v=v+w*g.array(target['POSITION'])
      if 'skin'in node:v=g._skinned(node,at,v,place)
      else:
        v=v@place[i][:3,:3].T+place[i][:3,3]
        if np.linalg.det(place[i][:3,:3])<0:tri=tri[:,::-1]
      mat=g.doc['materials'][p['material']]if 'material'in p else {}
      out[name]=Part(name,v,tri,bool(mat.get('doubleSided')))
    return out
def descendants(g,roots):
    sel=set(roots);Q=list(sel)
    while Q:
        i=Q.pop()
        for j in g.nodes[i].get('children',[]):
            if j not in sel:sel.add(j);Q.append(j)
    return sel
