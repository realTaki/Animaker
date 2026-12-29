from pathlib import Path
import sys,hashlib,json,numpy as np,collections
D=Path(__file__).resolve().parent;S=Path('${ANIMAKE_CC0_SOURCE_ROOT}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path[:0]=[str(S),str(R)]
from donor_probe import patch_assets,mesh_data,components
raw=patch_assets()[0]['PC_akane.fbx'];assert hashlib.sha256(raw).hexdigest()=='6dc8bfd74835e482f625a6a27843d2780a898153fef5a0a51de060bfe476e926'
G=mesh_data(raw)['Body'];cc=components(G['P'],G['F']);P=G['P'];src=json.loads(Path('${ANIMAKE_PRIOR_CARRIER_STUDY}/results/carrier-comparison.json').read_text())['models']['Akane PC'];ids=src['neutralSourceSubset'];print('selected',ids)
for i in ids:
 c=cc[i];print(i,c['tri'],c['rawV'],c['loops'],c['mid'])
for k,v in G['shapes'].items():
 vs=np.linalg.norm(v,axis=1);row=[(i,round(1000*float(vs[cc[i]['rawVIndices']].max()),3))for i in ids if np.any(vs[cc[i]['rawVIndices']]>1e-8)]
 if row:print(k,row)
