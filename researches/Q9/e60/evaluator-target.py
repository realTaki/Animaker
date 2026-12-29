"""After A/B seal only: exact actual author Right's selected 8 local channels on neutral.
No optimization or geometry editing; T is controlled evaluator, not author complete clip.
"""
from pathlib import Path
import sys,json,hashlib,struct,copy
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=PosedGLB(S)
assert (D/'candidate-preheld.sha256').exists()
raw=S.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+jlen]);b=raw[28+jlen:];orig=copy.deepcopy(doc);base=next(a for a in doc['animations']if a['name']=='Helm_Loop');target=next(a for a in doc['animations']if a['name']=='Helm_Right')
nodeids=json.loads((D/'source-qualification.json').read_text())['selected_8_nodes']
r={(k['target']['node'],k['target']['path']):target['samplers'][k['sampler']]for k in target['channels']};new=copy.deepcopy(base);new['name']='e60_controlled_reflect';rows=[]
for ch in new['channels']:
 k=(ch['target']['node'],ch['target']['path']);s=new['samplers'][ch['sampler']]
 if k[0]in nodeids and k[1]=='rotation':
  old=copy.deepcopy(s);assert np.array_equal(m.array(old['input']),m.array(r[k]['input']));new['samplers'][ch['sampler']]=copy.deepcopy(r[k]);rows.append({'target_node':k[0],'original_author_Right_sampler':r[k],'neutral_sampler_metadata':old})
assert len(rows)==8
doc['animations'].append(new);assert doc['animations'][:-1]==orig['animations'];j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);T=D/'private-T-controlled.glb';size=12+8+len(j)+8+len(b);T.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(b),b'BIN\0')+b)
o=PosedGLB(T);assert bytes(o.file.bin)==b
r={'scope':'Evaluator-only blend of actual unchanged authored Right eight local selected rotation tracks on exact actual common authored neutral remaining tracks. Not author complete Right animation; original actual full Right still present separately. No candidate input.','candidate_preheld_manifest_SHA256':sha(D/'candidate-preheld.sha256'),'source_SHA256':sha(S),'target_native_SHA256':sha(T),'original_BIN_exact':True,'eight_true_author_Right_native_samplers':rows,'other_channels_native_neutral_exact':True}
(D/'target-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
