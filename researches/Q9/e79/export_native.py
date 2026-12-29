"""Candidate export only: keep source geometry/J/source W outside exact oracle domain and all source native references."""
from qualify import *
import struct
from copy import deepcopy
def write(path,doc,data):
 doc['buffers'][0]['byteLength']=len(data);js=json.dumps(doc,separators=(',',':')).encode();js+=b' '*((-len(js))%4);data+=b'\0'*((-len(data))%4)
 path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(data))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(data),b'BIN\0')+data)
def main():
 g=PosedGLB(SRC);i,k,name,p=next(x for x in g.surfaces()if x[2]==OWNER);at=p['attributes'];z=np.load(D/'private-source-domain.npz');f=np.load(D/'private-fitted-weights.npz');sel=z['selected'];group=z['group'];ix=z['ix'];ids=z['ids'];mapping={int(b):k for k,b in enumerate(ids)};index=np.searchsorted(group,ix[sel]);assert np.array_equal(group[index],ix[sel]);j=g.array(at['JOINTS_0']).astype(int);native_slot=np.asarray([[mapping[int(k)]for k in rr]for rr in j[sel]])
 results={}
 for a in 'AB':
    W=g.array(at['WEIGHTS_0']).astype('<f4');W[sel]=np.take_along_axis(f[a][index],native_slot,axis=1).astype('<f4')
    d=deepcopy(g.doc);data=bytearray(g.file.bin);data+=b'\0'*((-len(data))%4);v=len(d['bufferViews']);d['bufferViews'].append({'buffer':0,'byteOffset':len(data),'byteLength':W.nbytes});data+=W.tobytes();aidx=len(d['accessors']);d['accessors'].append({'bufferView':v,'componentType':5126,'count':len(W),'type':'VEC4','min':W.min(0).tolist(),'max':W.max(0).tolist()});d['meshes'][g.nodes[i]['mesh']]['primitives'][k]['attributes']['WEIGHTS_0']=aidx;write(D/f'private-{a}.glb',d,bytes(data));results[a]={'candidate_sha256':SHA(D/f'private-{a}.glb'),'actual_native_new_W_accessor':aidx,'actual_selected_raw_rows':int(sel.sum())}
 (D/'export-receipt.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results,indent=2))
if __name__=='__main__':main()
