"""Check each physical Pilot fringe leaf as a single front/back surface pair.

Read the actual exported triangulation in its rest frame, not the source
parametrization. Pilot's existing drawing UV carries the authored leaf ID.
Excludes coplanar and tangential contacts per base.qa's gate. Neighbouring
overlapping leaves, scalp, outline hull and body are *not* covered by this test.
"""
import argparse,json,struct,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.qa.strict_crossing_gate import exact,mesh

def audit(path):
    raw=path.read_bytes();size=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+size])
    _,pos,tri,_=mesh(path,'Hair',0)
    nodes=[n for n in j['nodes'] if n.get('name')=='Hair' and 'mesh' in n]
    prim=j['meshes'][nodes[0]['mesh']]['primitives'][0]
    a=j['accessors'][prim['attributes']['TEXCOORD_0']];view=j['bufferViews'][a['bufferView']]
    if (a.get('type'),a.get('componentType'),a.get('count'))!=('VEC2',5126,len(pos)) or 'sparse' in a or view.get('buffer',0)!=0:raise ValueError('Expected ordinary float32 Pilot drawing coordinates')
    uv=np.ndarray((len(pos),2),'<f4',buffer=raw,offset=28+size+view.get('byteOffset',0)+a.get('byteOffset',0),strides=(view.get('byteStride',8),4))
    ids=np.floor(uv[tri,0]/100).astype(int)
    if not np.all(ids==ids[:,:1]):raise ValueError('Triangle crosses semantic leaf groups')
    output=[]
    for leaf in range(1,8):
        select=ids[:,0]==leaf
        if not select.any():raise ValueError(f'Missing physical fringe leaf {leaf}')
        indices=np.flatnonzero(select);faces=tri[indices]
        hit=exact(pos,faces,np.ones(len(faces),dtype=bool))
        output.append(dict(leaf=leaf,triangles=len(faces),strictCrossings=len(hit),examples=indices[hit[:5]].tolist()))
    return output
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('glb',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
    result=audit(a.glb);print(json.dumps(result,indent=1));sys.exit(int(a.check and any(q['strictCrossings'] for q in result)))
