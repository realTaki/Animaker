"""Portable byte-identical geometry receipt with the JS v1 implementation.
No external dependencies. Only named numeric positions/triangle indices.
"""
import hashlib,math,numbers,struct,re

def geometry_receipt_bytes(records):
    if not isinstance(records,(list,tuple)) or not records:
        raise ValueError('Expected a nonempty ordered geometry record list')
    chunks=[];seen=set();total=0
    for r in records:
        if not isinstance(r,dict) or not isinstance(r.get('name'),str) or not r['name'] or r['name'] in seen:
            raise ValueError('Expected unique nonempty mesh names')
        name=r['name'].encode('utf-8',errors='strict');seen.add(r['name'])
        p=r.get('positions');f=r.get('indices')
        if not isinstance(p,(list,tuple)) or not isinstance(f,(list,tuple)) or not p or not f or len(p)%3 or len(f)%3:
            raise ValueError('Expected nonempty flat XYZ and triangle-index arrays')
        n=len(p)//3
        if max(len(name),len(p),len(f))>0xffffffff:raise ValueError('Receipt field exceeds Uint32 length')
        total+=12+len(name)+4*(len(p)+len(f))
        if total>0xffffffff:raise ValueError('Receipt exceeds supported byte length')
        xyz=bytearray(4*len(p));idx=bytearray(4*len(f))
        for i,v in enumerate(p):
            if not isinstance(v,numbers.Real) or isinstance(v,bool):raise ValueError('Expected finite Float32 position coordinates')
            try:
                z=float(v)
                if not math.isfinite(z):raise ValueError('Expected finite Float32 position coordinates')
                struct.pack_into('<f',xyz,4*i,z)
            except (OverflowError,struct.error) as e:raise ValueError('Expected finite Float32 position coordinates') from e
            if not math.isfinite(struct.unpack_from('<f',xyz,4*i)[0]):raise ValueError('Expected finite Float32 position coordinates')
        for i,v in enumerate(f):
            if isinstance(v,bool):raise ValueError('Expected unsigned in-range triangle indices')
            # Match JS Number.isInteger: integral JSON floats are allowed.
            if isinstance(v,numbers.Integral):v=int(v)
            elif isinstance(v,numbers.Real) and math.isfinite(v) and int(v)==v:v=int(v)
            else:raise ValueError('Expected unsigned in-range triangle indices')
            if v<0 or v>=n or v>0xffffffff:raise ValueError('Expected unsigned in-range triangle indices')
            struct.pack_into('<I',idx,4*i,v)
        chunks.extend([struct.pack('<III',len(name),len(p),len(f)),name,xyz,idx])
    return b''.join(chunks)

def geometry_receipt(records):
    data=geometry_receipt_bytes(records)
    return dict(protocol='indexed-geometry-le-v1',meshCount=len(records),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def verify_geometry_receipt(expected,actual):
    """Fail before screenshot capture if these exact geometry receipts differ."""
    keys=('protocol','meshCount','bytes','sha256')
    def valid(r):
        return (isinstance(r,dict) and r.get('protocol')=='indexed-geometry-le-v1'
                and type(r.get('meshCount')) is int and r['meshCount']>0
                and type(r.get('bytes')) is int and 37<=r['bytes']<=0xffffffff
                and r['meshCount']<=r['bytes']//37
                and isinstance(r.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',r['sha256']))
    if not valid(expected) or not valid(actual) or any(expected[k]!=actual[k] for k in keys):
        raise ValueError('Rendered geometry receipt mismatch')
