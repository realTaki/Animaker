"""Read exact existing native Manju role GLB; compare actual physical P/I and seam skin. No export or fit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
repo,mesh,glb,replay,out=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'));from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(mesh)=='45e969a29af4f99823e4adc9b03891856e0a7b2c3c1fbfb4e583880fe6e57316'
assert sha(glb)=='f4477d69c7335905048fdef75c865b4faf07e950f2b41562a800b679050af726'
x=json.load(open(mesh));r=json.load(open(replay));assert r['allFrozenMeshNumericValuesExact'] and r['frozenLocalAdapterGeometrySHA']==sha(mesh)
m=PosedGLB(glb);lookup={z['name']:z for z in m.doc['meshes']};rows=[];seam=[]
for k,(q,proof) in enumerate(zip(x['results'],r['locks'],strict=True)):
 name='new-hair.'+q['name'];assert q['name']==proof['name'];z=lookup[name];p=z['primitives'][0];e=z['extras'];n=e['physicalVertices'];map_=np.array(e['physicalVertexMap'],int)
 P=np.asarray(q['mesh']['P'],'f4');F=np.asarray(q['mesh']['F'],int);orig=m.array(p['attributes']['POSITION']);I=m.array(p['indices']).reshape(-1,3);J=m.array(p['attributes']['JOINTS_0']);W=m.array(p['attributes']['WEIGHTS_0']);assert np.array_equal(map_[:n],np.arange(n));assert len(P)==n==proof['physicalV'] and len(F)==proof['physicalT'];assert np.array_equal(orig,P[map_]);assert np.array_equal(map_[I],F);assert np.array_equal(J,J[:n][map_])and np.array_equal(W,W[:n][map_]);
 if k<15:
  c=q['rootStationCount'];a=q['mesh']['railIndices'];seam.append({s:(orig[a[s][:c]],J[a[s][:c]],W[a[s][:c]])for s in ('left','right')})
 rows.append({'name':q['name'],'nativeV':len(orig),'physicalV':n,'triangles':len(F),'exactRawPToPhysicalMap':True,'exactMappedTriangleIndices':True,'duplicateJointWeightSlotsExact':True})
for i in range(15):
 a,b=seam[i]['right'],seam[(i+1)%15]['left'];assert all(np.array_equal(u,v)for u,v in zip(a,b));assert len(a[0])==12
rec={'scope':'Read-only frozen actual Manju candidate-v1 GLB physical P/I mapping and paired crown native weights exact. Patch replay numerically identical to prior local adapter; no new GLB or full role readback, no fit or art claim. Native UV seam rendered duplicate rows mapped to physical position; no G1 or contact claim.','originalGLBSHA':sha(glb),'originalMeshSHA':sha(mesh),'apexReplaySHA':sha(replay),'all28ExactMappedP_I':True,'all15CrownSeamP_J_WExact':True,'crownPairSamples':[len(z['right'][0])for z in seam],'nativeHairV':sum(z['nativeV']for z in rows),'physicalHairV':sum(z['physicalV']for z in rows),'nativeHairT':sum(z['triangles']for z in rows),'rows':rows}
assert len(rows)==28;out.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in rec.items()if k!='rows'},indent=2))
