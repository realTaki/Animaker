"""Audit actual tarsal-cap/cornea interpenetration on a portable glTF.
Reads anatomical role tags, not mesh order or inferred names; accepts siblings
in one bind frame, uncompressed GLB triangles and ordinary POSITION morphs.
Rigid shared ancestors cancel; non-identity per-part transforms are rejected.
Counts strict triangle crossings, not touching, overlap of coplanars or render occlusion.
"""
import argparse, json, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from base.qa.strict_crossing_gate import exact

def audit(path, poses):
    raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);start=28+n
    def acc(k):
        a=j['accessors'][k];v=j['bufferViews'][a['bufferView']];nd={'VEC3':3,'SCALAR':1}[a['type']];dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']])
        if 'sparse' in a or v.get('buffer',0):raise ValueError('Unsupported compressed or external accessor')
        return np.ndarray((a['count'],nd),dtype,buffer=raw,offset=start+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dtype.itemsize*nd),dtype.itemsize)).copy()
    parent={c:i for i,x in enumerate(j['nodes']) for c in x.get('children',[])}
    roles={}
    for i,node in enumerate(j['nodes']):
        e=node.get('extras',{});role=e.get('role')
        if role not in ['Sclera and fixed iris','Upper eyelid skin','Lower eyelid skin']:continue
        if set(node)&{'translation','rotation','scale','matrix','skin'}:raise ValueError('Expected relative rest-frame eye siblings')
        m=j['meshes'][node['mesh']];p=m['primitives'][0]
        if len(m['primitives'])!=1 or p.get('mode',4)!=4:raise ValueError('Expected a single triangle surface')
        P=acc(p['attributes']['POSITION']).astype(float);F=acc(p['indices']).reshape(-1,3).astype(int) if 'indices' in p else np.arange(len(P)).reshape(-1,3)
        keys=[acc(t['POSITION']).astype(float) for t in p.get('targets',[])]
        if role!='Sclera and fixed iris' and (m.get('extras',{}).get('targetNames',[])!=['Blink_1_3','Blink_2_3','Blink'] or len(keys)!=3):raise ValueError('Expected the three anatomical blink targets')
        roles[(e['side'],role)]=(P,F,keys,parent[i])
    out={}
    for side in ['L','R']:
        P,F,_,host=roles[(side,'Sclera and fixed iris')];out[side]={}
        for pose in poses:
            tally={}
            for role in ('Upper eyelid skin','Lower eyelid skin'):
                V,T,keys,h=roles[(side,role)]
                if host!=h:raise ValueError('Optic surfaces do not share a rest frame')
                V=V.copy()
                for ix,key in enumerate(keys,1):V+=key*max(0,1-abs(3*pose-ix))
                ff=np.vstack([F,T+len(P)]);sel=np.arange(len(ff))>=len(F);hit=exact(np.vstack([P,V]),ff,sel);hit=hit[(hit[:,0]<len(F))&(hit[:,1]>=len(F))]
                tally[role]=len(hit)
            out[side][str(pose)]=tally
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('glb',type=Path);ap.add_argument('--poses',default='0,.083333,.166667,.25,.333333,.5,.666667,.833333,1');ap.add_argument('--check',action='store_true');args=ap.parse_args();data=audit(args.glb,[float(x) for x in args.poses.split(',')]);print(json.dumps(data,indent=2));sys.exit(1 if args.check and any(count for p in data.values() for roles in p.values() for count in roles.values()) else 0)
