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

def audit(path, poses, ink=False, lower_ink=False, housing=False):
    if not poses or any(not np.isfinite(t) or not 0 <= t <= 1 for t in poses):raise ValueError("Blink samples must be finite and in [0,1]")
    raw=path.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);start=28+n
    def acc(k):
        a=j['accessors'][k];v=j['bufferViews'][a['bufferView']];nd={'VEC3':3,'SCALAR':1}[a['type']];dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']])
        if 'sparse' in a or v.get('buffer',0):raise ValueError('Unsupported compressed or external accessor')
        return np.ndarray((a['count'],nd),dtype,buffer=raw,offset=start+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',dtype.itemsize*nd),dtype.itemsize)).copy()
    parent={c:i for i,x in enumerate(j['nodes']) for c in x.get('children',[])}
    fixed={'Sclera and fixed iris','Globe rear','Scleral rim wall'}
    roles={};lower_pens={'L':[],'R':[]}
    for i,node in enumerate(j['nodes']):
        e=node.get('extras',{});role=e.get('role')
        if role not in ['Sclera and fixed iris','Upper eyelid skin','Lower eyelid skin']+(['Physical tapered upper lash'] if ink else [])+(['Tapered lower lash'] if lower_ink else [])+(['Globe rear','Scleral rim wall','Lower waterline'] if housing else []):continue
        if set(node)&{'translation','rotation','scale','matrix','skin'}:raise ValueError('Expected relative rest-frame eye siblings')
        m=j['meshes'][node['mesh']];p=m['primitives'][0]
        if len(m['primitives'])!=1 or p.get('mode',4)!=4:raise ValueError('Expected a single triangle surface')
        P=acc(p['attributes']['POSITION']).astype(float);F=acc(p['indices']).reshape(-1,3).astype(int) if 'indices' in p else np.arange(len(P)).reshape(-1,3)
        keys=[acc(t['POSITION']).astype(float) for t in p.get('targets',[])]
        if role in fixed and keys:raise ValueError('Physical optical housing must stay fixed during a blink')
        if role not in fixed and (m.get('extras',{}).get('targetNames',[])!=['Blink_1_3','Blink_2_3','Blink'] or len(keys)!=3):raise ValueError('Expected the three anatomical blink targets')
        bound=(P,F,keys,parent[i]);side=e['side']
        if role=='Scleral rim wall':
            half=e.get('rimHalf')
            if half not in ('upper','lower'):raise ValueError('Missing unambiguous upper/lower wall tag')
            role+=' '+half
        if role=='Tapered lower lash':
            lower_pens[side].append(bound)
        else:
            if (side,role) in roles:raise ValueError(f'Duplicate primary eye role {side}/{role}')
            roles[side,role]=bound
    pairs=[('Sclera and fixed iris',r,r) for r in ('Upper eyelid skin','Lower eyelid skin')]
    if ink:pairs += [('Upper eyelid skin','Physical tapered upper lash','Upper lash vs lid cap'),('Sclera and fixed iris','Physical tapered upper lash','Upper lash vs globe')]
    def posed(surface,q):
        points,faces,keys,host=surface
        moved=points.copy()
        for i,key in enumerate(keys,1):moved+=key*max(0,1-abs(3*q-i))
        return moved,faces,host
    out={}
    for side in ('L','R'):
        out[side]={};checks=list(pairs)
        if lower_ink:
            # All independently moving lower lashes must be audited, not just
            # the last sibling with the same role. Report nose-to-temple order.
            if not lower_pens[side]:raise ValueError(f'No lower lash geometry for side {side}')
            for i,bound in enumerate(sorted(lower_pens[side],key=lambda p:abs(p[0][:,0].mean()))):
                pen=f'Lower lash {i+1}';roles[side,pen]=bound
                checks.extend((target,pen,f'{pen} vs {label}') for target,label in
                              [('Lower eyelid skin','lid cap'),('Sclera and fixed iris','globe')])
        if housing:
            structures=['Globe rear','Scleral rim wall upper','Scleral rim wall lower']
            movers=['Upper eyelid skin','Lower eyelid skin','Lower waterline']+(['Physical tapered upper lash'] if ink else [])+([f'Lower lash {i+1}' for i in range(len(lower_pens[side]))] if lower_ink else [])
            checks.append(('Sclera and fixed iris','Lower waterline','Lower waterline vs cornea'))
            checks.extend((r,m,f'{m} vs {r}') for r in structures for m in movers)
        for pose in poses:
            tally={}
            for role_a,role_b,label in checks:
                P,F,host=posed(roles[side,role_a],pose);V,T,h=posed(roles[side,role_b],pose)
                if host!=h:raise ValueError('Optic surfaces do not share a rest frame')
                ff=np.vstack([F,T+len(P)]);sel=np.arange(len(ff))>=len(F);hit=exact(np.vstack([P,V]),ff,sel);hit=hit[(hit[:,0]<len(F))&(hit[:,1]>=len(F))]
                tally[label]=len(hit)
            out[side][str(pose)]=tally
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('glb',type=Path);ap.add_argument('--poses',default='0,.083333,.166667,.25,.333333,.5,.666667,.833333,1');ap.add_argument('--check',action='store_true');ap.add_argument('--ink',action='store_true',help='Also check real animated upper ink against moving cover and cornea');ap.add_argument('--lower-ink',action='store_true',help='Check every real lower lash against its moving lid and cornea');ap.add_argument('--housing',action='store_true',help='Additionally test actual rear cap, upper/lower physical sidewalls, and waterline');args=ap.parse_args();data=audit(args.glb,[float(x) for x in args.poses.split(',')],ink=args.ink,lower_ink=args.lower_ink,housing=args.housing);print(json.dumps(data,indent=2));sys.exit(1 if args.check and any(count for p in data.values() for roles in p.values() for count in roles.values()) else 0)
