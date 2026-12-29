import sys, json,hashlib, numpy as np
from pathlib import Path
sys.path.insert(0, '${ANIMAKE_CC0_SOURCE_ROOT}')
from donor_probe import patch_assets,mesh_data,components
from inspect_fbx import FBX,text
sys.path.insert(0,'${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa')
from strict_crossing_gate import cross_exact,exact
from scipy.spatial import cKDTree
p,paths=patch_assets();raw=p['PC_akane.fbx']; d=mesh_data(raw); body=d['SiroinoSotai_PC']; garment=d['C_inner']
print('Actual source FBX',hashlib.sha256(raw).hexdigest(),flush=True)
print('Models',list(d),flush=True)
info={'sourceCreator':'minto_akayama','catalog':'https://booth.pm/ja/items/8861598','sourceFBXSHA256':hashlib.sha256(raw).hexdigest(),'sourceSHA256patch':hashlib.sha256(Path('${ANIMAKE_CC0_SOURCE_ROOT}/private/Akane_1.1_patch.zip').read_bytes()).hexdigest(),'sourceScope':'CC0 original authored Akane; no raw geometry, texture, rig or other third-party source distributed','nativeMesh':{}}
for name,g in [('SiroinoSotai_PC',body),('C_inner',garment)]:
 cc=components(g['P'],g['F']); print(name, len(g['P']),len(g['T']),g['P'].min(0),g['P'].max(0))
 r={'V':len(g['P']),'T':len(g['T']),'components':[],'jointRows':len(g['skin']),'uv_rows':list(g['TU'].shape),'shape_count':len(g['shapes']),'shapeStats':{}}
 for i,c in enumerate(cc): 
  r['components'].append({k:c[k] for k in ('tri','rawV','bounds','boundaryEdges','nonman','sameDir','loops')})
  print('comp', i, c['tri'],c['rawV'],c['bounds'],c['loops'][:8])
 for key in ('Spine_L','Chest_L','Chest_M','Shoulder_Slim','UpperArm_L','All_L','All_Slim'):
  q=g['shapes'][key];n=np.linalg.norm(q,axis=1);row={'nonzeroV':int((n>1e-7).sum()),'max_mm':float(n.max()*1000),'active_components':[int((n[c['rawVIndices']]>1e-7).sum())for c in cc]}
  r['shapeStats'][key]=row;print(key,row)
 sw=np.zeros(len(g['P'])); bad=set()
 for joint,ix,w in g['skin']: np.add.at(sw,ix,np.where(np.isfinite(w),w,0));bad.update(ix[~np.isfinite(w)].tolist())
 r['invalid_weight_rows']=len(bad);r['zero_weight_rows']=int((sw<1e-8).sum());r['max_weight_norm_error']=float(np.max(np.abs(sw-1)))
 print('weights',r['invalid_weight_rows'],r['zero_weight_rows'],r['max_weight_norm_error'],flush=True)
 info['nativeMesh'][name]=r
bc=components(body['P'],body['F']); gc=components(garment['P'],garment['F'])
assert len(gc)>0
print('neutral cross...',flush=True)
pairs=cross_exact(body['P'],body['T'],garment['P'],garment['T'])
print('neutral full cross',len(pairs))
info['neutral_cross']={'strictPairs':len(pairs),'per_garment_component':[]}
for i,c in enumerate(gc):
 mask=np.isin(garment['T'],c['rawVIndices']).all(1)
 print(i, int(np.isin(pairs[:,1],np.flatnonzero(mask)).sum()),flush=True)
 info['neutral_cross']['per_garment_component'].append(int(np.isin(pairs[:,1],np.flatnonzero(mask)).sum()))
ps=garment['P'];bb=body['P'];g=gc[0];idx=g['rawVIndices']
d0=cKDTree(bb).query(ps[idx])[0]
print('G0 distances nearest vertex mm',np.percentile(d0*1000,[0,5,50,95,100]).tolist(),flush=True)
info['neutral_cross']['G0_nearest_source_vertex_mm']=np.percentile(d0*1000,[0,5,50,95,100]).tolist()
# Source-only shape controls singles, not held combinations or fitted candidates.
for k in ('Chest_L','Spine_L'):
 b=body['P']+body['shapes'][k]; c=garment['P']+garment['shapes'][k]
 rr=cross_exact(b,body['T'],c,garment['T'])
 print('native source single shape',k,'cross',len(rr),flush=True)
 info['source_single_shape_contact_'+k]={'strictPairs':len(rr),'G0':int(np.isin(rr[:,1],np.flatnonzero(np.isin(garment['T'],idx).all(1))).sum())}
Path('qualification.json').write_text(json.dumps(info,indent=2))
