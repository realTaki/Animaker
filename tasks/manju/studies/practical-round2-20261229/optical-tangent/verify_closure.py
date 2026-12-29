"""Verify actual stock GLB changes against frozen closed predecessor, not just builder variables."""
import json,hashlib,struct,copy,sys
from pathlib import Path
import numpy as np
D=Path(__file__).parent; sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_BRIDGE_WORK}/candidate.glb'));Q=D/'candidate.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def decode(p):
 raw=p.read_bytes();n=struct.unpack_from('<I',raw,12)[0];j=json.loads(raw[20:20+n]);o=20+n;s=struct.unpack_from('<I',raw,o)[0];return j,raw[o+8:o+8+s]
j,b=decode(P);k,c=decode(Q);assert c[:len(b)]==b
a=PosedGLB(P);d=PosedGLB(Q);pa={n:(i,g,p)for i,g,n,p in a.surfaces()};pd={n:(i,g,p)for i,g,n,p in d.surfaces()};assert pa.keys()==pd.keys()
mp=json.loads((D/'private-native-rings.json').read_text());restore=copy.deepcopy(k);restore['bufferViews']=restore['bufferViews'][:len(j['bufferViews'])];restore['accessors']=restore['accessors'][:len(j['accessors'])];restore['buffers']=j['buffers']
eyes={}
for s in ('R','L'):
 n=f'eye.{s}/0';i,g,p=pd[n];old=pa[n][2];at=restore['meshes'][restore['nodes'][i]['mesh']]['primitives'][g]['attributes']
 for v in ('POSITION','NORMAL'):at[v]=old['attributes'][v]
 r={int(t):np.asarray(ids,dtype=int)for t,ids in mp[s]['eye_raw_rows'].items()}
 x=a.array(old['attributes']['POSITION']);y=d.array(p['attributes']['POSITION']);nx=a.array(old['attributes']['NORMAL']);ny=d.array(p['attributes']['NORMAL'])
 pi=np.flatnonzero(np.any(x!=y,axis=1));ni=np.flatnonzero(np.any(nx!=ny,axis=1));assert set(pi)==set(r[5]);assert set(ni)<=set(np.r_[r[4],r[5],r[6]])
 assert all(np.array_equal(a.array(v),d.array(p['attributes'][m]))for m,v in old['attributes'].items()if m not in ('POSITION','NORMAL'))
 eyes[s]={'raw_P_only_R5_rows':len(pi),'raw_N_only_R4_R5_R6_rows':len(ni),'P_max_mm':float(np.linalg.norm(y-x,axis=1).max()*1000),'all_other_attribute_exact':True,'I_exact':bool(np.array_equal(a.triangles(n,old),d.triangles(n,p)))}
assert restore==j
x={p.name:p for p in a.parts()};y={p.name:p for p in d.parts()};non=[n for n in x if n not in ('eye.R/0','eye.L/0')];assert all(np.array_equal(x[n].points,y[n].points)and np.array_equal(x[n].triangles,y[n].triangles)for n in non)
r={'closure_sha256':sha(P),'candidate_sha256':sha(Q),'closure_BIN_exact_prefix_bytes':len(b),'closure_JSON_exact_after_only_appended_P_N_restore':True,'nonoptic_world_P_I_all_exact':len(non),'whole_actual_triangle_count':sum(len(z.triangles)for z in y.values()),'eyes':eyes}
(D/'closure-readback.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
