"""Rebuild exact prior private head subset from original native Blender import arrays."""
from pathlib import Path
from collections import defaultdict
import argparse,hashlib,json
import numpy as np
EXPECTED='e3e750f228bedfb8e1bbde460fa3cd13a10ab8801cfc215329dacab875b784e6'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def parts_exact(P,I):
    Q,inv=np.unique(P,axis=0,return_inverse=True); F=inv[I];adj=defaultdict(set)
    for t in F:
        for i,j in zip(t,np.roll(t,-1)):
            adj[int(i)].add(int(j));adj[int(j)].add(int(i))
    seen=set();components=[]
    for i in adj:
        if i in seen:continue
        todo=[i];seen.add(i);C=[]
        while todo:
            j=todo.pop();C.append(j)
            for k in adj[j]:
                if k not in seen:seen.add(k);todo.append(k)
        C=np.asarray(C);mask=np.isin(F[:,0],C);v=Q[C]
        components.append(dict(mask=mask,V=len(C),T=int(mask.sum()),bbox=[v.min(0).tolist(),v.max(0).tolist()]))
    return sorted(components,key=lambda x:-x['V'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--arrays',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    assert sha(a.arrays)=='6f581a11e189239ff68a89d7f05bc49cb6e0e4dfb4424441574de4494e9f398b'
    data={m['name']:m for m in json.load(open(a.arrays))}
    class Part:
        def __init__(self,name,obj,ids):
            d=data[obj];T=np.asarray(d['triangles'],dtype=np.int32);ids=np.arange(len(T),dtype=np.int32) if ids is None else np.asarray(ids,dtype=np.int32)
            subset=T[ids];used=np.unique(subset)
            self.name=name;self.obj=obj;self.P=np.asarray(d['vertices'])[used];self.I=np.searchsorted(used,subset).astype(np.int32)
            self.N=np.asarray(d['sourceCornerNormals'])[ids];self.source_vertex_indices=used;self.source_triangle_indices=ids
    B=data['Body'];P=np.asarray(B['vertices']);T=np.asarray(B['triangles']);mat=np.asarray(B['triMaterial'])
    hairIDs=np.where(mat==0)[0];hairParts=parts_exact(P,T[hairIDs]);assert [p['T'] for p in hairParts[:3]]==[1702,215,156]
    neckIDs=np.where(mat==1)[0];bParts=parts_exact(P,T[neckIDs]);assert bParts[8]['T']==448
    parts=[Part('Face','Face',None),Part('Face_Eye','Face_Eye',None),Part('Brow','Brow',None),Part('EyeStar','EyeStar',None),Part('Iris_glints_hair_material','Body',hairIDs[np.logical_or.reduce([x['mask'] for x in hairParts[3:]])]),Part('Upper_body_connected_448T','Body',neckIDs[bParts[8]['mask']]),*[Part('Hair_'+str(j),'Body',hairIDs[x['mask']]) for j,x in enumerate(hairParts[:3])]]
    v=np.concatenate([x.P for x in parts]);target=(v.min(0)+v.max(0))/2;scale=640*.83/np.ptp(v[:,2])
    offsets=np.cumsum([0]+[len(p.I) for p in parts]); voff=np.cumsum([0]+[len(p.P) for p in parts])
    np.savez_compressed(a.output,P=v,I=np.concatenate([x.I+voff[j] for j,x in enumerate(parts)]),N=np.concatenate([x.N for x in parts]),triangle_part=np.concatenate([np.full(len(x.I),j+1,np.uint8) for j,x in enumerate(parts)]),triangle_source_index=np.concatenate([x.source_triangle_indices for x in parts]),vertex_part=np.concatenate([np.full(len(x.P),j+1,np.uint8) for j,x in enumerate(parts)]),vertex_source_index=np.concatenate([x.source_vertex_indices for x in parts]),part_name=np.asarray([x.name for x in parts]),source_object_name=np.asarray([x.obj for x in parts]),triangle_offsets=offsets,vertex_offsets=voff,target=target,scale=scale)
    got=sha(a.output); print('exact source subset',len(v),int(offsets[-1]),got); assert got==EXPECTED
if __name__=='__main__':main()
