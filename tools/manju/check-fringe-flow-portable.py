"""Check the actual standard R74 fixed head/skin/jaw ink retained, and
four physical fringe meshes and derived decorations only changed. Require
physical real UV and topology exact, and actual previous posterior/back
garment limits preserved in the corresponding audit reports."""
import argparse,sys,json,hashlib,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('prior_glb',type=Path);p.add_argument('candidate_glb',type=Path);p.add_argument('prior_audit',type=Path);p.add_argument('candidate_audit',type=Path);p.add_argument('prior_posterior',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from topology_gate import GLB
A=GLB(a.prior_glb);B=GLB(a.candidate_glb)
def attrs(g):
 R={}
 for n in g.doc['nodes']:
  if 'mesh' not in n:continue
  p=g.doc['meshes'][n['mesh']]['primitives'][0]
  for k,i in p['attributes'].items():R[(n['name'],k)]=g.values(i)
  if 'indices' in p:R[(n['name'],'indices')]=g.values(p['indices'])
  for j,t in enumerate(p.get('targets',[])):
   for k,i in t.items():R[(n['name'],j,k)]=g.values(i)
 return R
old,new=attrs(A),attrs(B);assert old.keys()==new.keys();changed=[k for k in old if old[k]!=new[k]]
physical=sorted({k[0] for k in changed if k[0].startswith('hair_') and not k[0].startswith('hair_detail')})
assert len(physical)==4 and all(k[0].startswith(('hair_32_','hair_34_','hair_35_','hair_43_','hair_detail_')) for k in changed)
for n in physical:assert old[(n,'indices')]==new[(n,'indices')] and old[(n,'TEXCOORD_0')]==new[(n,'TEXCOORD_0')]
H=json.loads((a.prior_audit/'mesh-audit-input.json').read_text());D=json.loads((a.candidate_audit/'mesh-audit-input.json').read_text());assert H['F']==D['F'] and H['names']==D['names']
prev=json.loads(a.prior_posterior.read_text());now=json.loads((a.candidate_audit/'posterior-after.json').read_text());assert prev==now
cloth=json.loads((a.candidate_audit/'garment-after.json').read_text());assert cloth['strict_pairs']==0
x=json.loads((a.candidate_audit/'fringe-flow-contacts.json').read_text());before={tuple(map(tuple,t)) for t in x['before']['full_pairs'] if any('CLOTH:' in a[0] for a in t)};after={tuple(map(tuple,t)) for t in x['after']['full_pairs'] if any('CLOTH:' in a[0] for a in t)};assert before==after
# Physical jaw ink is well separated from any changed actual hair triangle.
stroke=B.sample('semantic_075_fixed_mandibular_surface_rim',0);max_y=max(v[1] for v in stroke['pos'])
for i in [32,34,35,43]:
 v=np.array(H['P'][i]);q=np.array(D['P'][i]);mask=np.any(v!=q,axis=1);f=np.array(D['F'][i]);tm=np.any(mask[f],axis=1);assert q[f[tm]][:,:,1].min()>max_y+.05
out={'assetSha256':hashlib.sha256(B.raw).hexdigest(),'old_keys':len(old),'new_keys':len(new),'changed_attribute_count':len(changed),'changed':changed,'changed_physical':physical,'preserved_prior_head_color_ink_all_shapes':True,'posterior_pairs_identical':len(prev['contacts']),'static_back_garment_pairs':cloth['strict_pairs'],'unchanged_old_other_garment_contacts':len(before),'jaw_ink_separated_from_changed_triangles':True}
a.out.write_text(json.dumps(out,indent=2));print({k:out[k] for k in ['changed_attribute_count','changed_physical','posterior_pairs_identical','static_back_garment_pairs','unchanged_old_other_garment_contacts']})
