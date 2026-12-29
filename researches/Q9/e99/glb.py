"""Small standard indexed GLB geometry fixture, positions local to knee centre in metres.
Independent readback. No native full-body/skin/material claim.
"""
import struct,json
from pathlib import Path
import numpy as np
def export_glb(path,P,F):
    p=np.asarray(P/1000,dtype='<f4'); f=np.asarray(F,dtype='<u2')
    pb=p.tobytes();fb=f.tobytes();raw=pb+fb;raw+=bytes((-len(raw))%4)
    d={'asset':{'version':'2.0','generator':'Animake Q9/e99 local source-chart fixture'},
       'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':'isolated anterior knee chart'}],
       'meshes':[{'primitives':[{'attributes':{'POSITION':0},'indices':1,'mode':4}]}],
       'buffers':[{'byteLength':len(raw)}],
       'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':len(pb),'target':34962},{'buffer':0,'byteOffset':len(pb),'byteLength':len(fb),'target':34963}],
       'accessors':[{'bufferView':0,'componentType':5126,'count':len(p),'type':'VEC3','min':p.min(0).tolist(),'max':p.max(0).tolist()},{'bufferView':1,'componentType':5123,'count':f.size,'type':'SCALAR','min':[int(f.min())],'max':[int(f.max())]}]}
    js=json.dumps(d,separators=(',',':'),allow_nan=False).encode();js+=b' '*((-len(js))%4)
    out=struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(raw))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(raw),b'BIN\x00')+raw
    Path(path).write_bytes(out)
def read_glb(path):
    b=Path(path).read_bytes()
    magic,ver,n=struct.unpack_from('<4sII',b)
    assert magic==b'glTF' and ver==2 and n==len(b)
    nj,t=struct.unpack_from('<I4s',b,12);assert t==b'JSON'
    d=json.loads(b[20:20+nj]); nb,t=struct.unpack_from('<I4s',b,20+nj);assert t==b'BIN\x00' and nb==len(b)-28-nj
    raw=b[28+nj:]
    prim=d['meshes'][d['nodes'][d['scenes'][d['scene']]['nodes'][0]]['mesh']]['primitives'][0]
    assert prim['mode']==4
    def read(a,ct,ty,dtype,shape):
        s=d['accessors'][a]; v=d['bufferViews'][s['bufferView']]
        assert s['componentType']==ct and s['type']==ty and v['buffer']==0 and 'sparse' not in s and 'byteStride' not in v
        off=v.get('byteOffset',0)+s.get('byteOffset',0)
        x=np.frombuffer(raw,dtype=dtype,offset=off,count=s['count']*shape).reshape(s['count'],shape).copy()
        assert off+x.nbytes<=v.get('byteOffset',0)+v['byteLength']
        return x
    p=read(prim['attributes']['POSITION'],5126,'VEC3','<f4',3)
    f=read(prim['indices'],5123,'SCALAR','<u2',1).reshape(-1,3)
    assert np.all(f<len(p)) and np.isfinite(p).all()
    return p,f
