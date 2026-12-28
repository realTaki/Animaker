"""Measure the single editable lip aperture in the final standard GLB.

Example: python -m reference.pilot.calibration.verify_oral_motion dist/anime-pilot-quad.glb
Scope: a real local seam and its moving neighbouring faces vs the head at
sampled weights. The strict-crossing test excludes common edges/tangencies;
these are pose samples, not a continuous collision certificate.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from base.qa.strict_crossing_gate import exact


def read(path):
    raw=Path(path).read_bytes()
    magic,version,total=struct.unpack_from('<4sII',raw)
    length,kind=struct.unpack_from('<II',raw,12)
    if (magic,version,total,kind)!=(b'glTF',2,len(raw),0x4E4F534A):
        raise ValueError('Expected a binary glTF 2.0 container')
    doc=json.loads(raw[20:20+length]); buf=memoryview(raw)[28+length:]
    def array(i):
        a=doc['accessors'][i]; v=doc['bufferViews'][a['bufferView']]
        t=np.dtype({5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']]); n={'VEC3':3,'SCALAR':1}[a['type']]
        return np.ndarray((a['count'],n),t,buf,v.get('byteOffset',0)+a.get('byteOffset',0),
                          strides=(v.get('byteStride',n*t.itemsize),t.itemsize)).copy()
    if any(n.get('name','').replace('_',' ').lower()=='continuous neutral mouth' for n in doc['nodes']):
        raise ValueError('Detached neutral lip overlay in final editable asset')
    nodes=[n for n in doc['nodes'] if n.get('extras',{}).get('role')=='editable.head']
    if len(nodes)!=1: raise ValueError('Expected exactly one editable head')
    mesh=doc['meshes'][nodes[0]['mesh']]; p,=mesh['primitives']
    target=mesh['extras']['targetNames'].index('Lips_part')
    point=array(p['attributes']['POSITION']).astype(float); delta=array(p['targets'][target]['POSITION']).astype(float)
    face=array(p['indices']).reshape(-1,3).astype(int); rings=p['extras']['realMeshEdgeLoops']['Oral.seam']
    return hashlib.sha256(raw).hexdigest(),point,delta,face,rings


def audit(path, count=9):
    if count<3 or count>65:raise ValueError('Use 3 to 65 ordered pose samples')
    sha,points,delta,faces,rings=read(path)
    local=np.isin(faces,np.unique(rings)).any(1)|(np.linalg.norm(delta[faces],axis=2)>1e-10).any(1)
    ids=rings[4]
    if len(rings)!=7 or len(ids)<16 or local.sum()<100:raise ValueError('Pilot oral region missing')
    values=[]
    for q in np.linspace(0,1,count):
        p=points+q*delta; xy=p[ids,:2]*1000
        area=abs(xy[:,0]@np.roll(xy[:,1],1)-xy[:,1]@np.roll(xy[:,0],1))/2
        values.append({'Lips_part':float(q),'apertureProjectedAreaMm2':float(area),
                       'strictCrossingPairs':len(exact(p,faces,local))})
    if any(x['strictCrossingPairs'] for x in values) or not all(a['apertureProjectedAreaMm2']<b['apertureProjectedAreaMm2'] for a,b in zip(values,values[1:])):
        raise ValueError('Lip sample crossed or did not open continuously over tested weights: '+str(values))
    return {'assetSha256':sha,'headFaces':len(faces),'selectedFaces':int(local.sum()),
            'ringCount':len(rings),'testedWeights':values}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset',type=Path);parser.add_argument('--samples',type=int,default=9)
    a=parser.parse_args();print(json.dumps(audit(a.asset,a.samples),indent=1))
