"""Independent exact scalar verification on private original face pair receipts; no native geometry/candidate edits."""
import json,sys
from pathlib import Path
D=Path(sys.argv[1]);r=json.loads((D/'result.json').read_text());rows=json.loads((D/'private-source-relative-contact-pairs.json').read_text());n=0
for a,b in zip(r['actual_pose_results'],rows):
 assert a['pose']==b['pose'];A={tuple(x)for x in b['source_original_face_pairs']};B={tuple(x)for x in b['candidate_surviving_face_pairs']};new={tuple(x)for x in b['new_pairs']};assert B-A==new and len(A)==a['A_strict_pairs'] and len(B)==a['B_strict_pairs'] and len(new)==a['new_strict_pairs'];n+=4
 assert sum(z['new_contact_count']['all']for z in a['actual_owner_caps'])==len(new);n+=1
assert len(rows)==4 and r['actual_cap_patch_T_removed']==10
assert all(x['silhouette_xor_px']==x['ordinary_geometry_clay_different_px']==0 and x['A_visible_incident_pixels']==x['B_visible_incident_pixels']==0 for x in r['actual_rest_geometry_views']);n+=8
print(json.dumps({'independent_contact_and_visual_scalar_checks':n,'pass':True,'no_native_mesh_or_candidate_replay':True},indent=2))
