"""Independent readback of frozen compression outputs against original known source roster; no fit or new held capture."""
import argparse,json,hashlib,numpy as np
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();D=a.run
q=json.loads((D/'qualification.json').read_text());c=json.loads((D/'private/candidates/candidate-receipt.json').read_text());r=json.loads((D/'private/evaluation/result.json').read_text());checks=[];res={};rms={'A':[],'B':[]}
for name,s in r['source_results'].items():
 z=np.load(D/'private'/f'{name}-source-roster.npz');P=z['native_P4'];t=z['station_t'];arms={}
 for arm,q0 in s['candidate_pair'].items():
  rr=c['candidate_pairs'][name][arm];f=D/'private/candidates'/name/f'{arm}-controls.npz';a=np.load(f);ids=a['ids'];Y=a['dense'];err=np.linalg.norm(Y-P,axis=2)*1000;RMS=float(np.sqrt(np.mean(err**2)));mx=float(err.max());native=q0['poses']['rest']['physical_vertex_error'];checks.extend([len(ids)==12 and ids[0]==0 and ids[-1]==len(P)-1 and np.all(np.diff(ids)>0),np.array_equal(a['controls'],P[ids]),np.array_equal(Y[ids],P[ids]),np.array_equal(Y[[0,-1]],P[[0,-1]]),abs(RMS-native['RMS_mm'])<=1e-5,abs(mx-native['max_mm'])<=1e-5,rr['native_export']['native_source_T']==rr['native_export']['native_candidate_T'],rr['coordinate_controls']==144])
  vr=q0['views'];orow=[x['owner_overlap']for x in vr if x['owner_overlap']['union_pixels']];iou=sum(z['intersection_pixels']for z in orow)/sum(z['union_pixels']for z in orow);original=q0['view_aggregate']['owner_visible_pooled_iou'];checks.append(abs(iou-original)<1e-12)
  # Independently recount stable original face-pair identity for all actual states.
  ids0=json.loads((D/'private/evaluation'/name/'private-source-contact-identity.json').read_text());native_new=0
  for label,x in ids0.items():
   a0={tuple(p)for p in x['source']};b0={tuple(p)for p in x[arm]['pairs']};new=b0-a0;checks.extend([new=={tuple(z)for z in x[arm]['new']},len(new)==q0['poses'][label]['new_source_relative_strict_contacts']['all']]);native_new+=len(new)
  checks.append(native_new==q0['new_source_relative_contact_occurrences']);arms[arm]={'independent_bind_RMS_mm':RMS,'independent_bind_max_mm':mx,'actual_native_rest_RMS_mm':native['RMS_mm'],'pooled_owner_IoU':iou,'recounted_novel_strict_occurrences':native_new};rms[arm].append(native['RMS_mm'])
 res[name]=arms
checks.extend([abs(np.mean(rms['A'])-r['A_equal_source_rest_vertex_RMS_mm'])<1e-12,abs(np.mean(rms['B'])-r['B_equal_source_rest_vertex_RMS_mm'])<1e-12]);assert all(checks),(sum(checks),len(checks));out={'checks':len(checks),'passed':int(sum(checks)),'source_known_bind_readback_and_exact_control_anchors':res,'no_additional_fit_or_view_capture':True};(D/'independent-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
