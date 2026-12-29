"""Run same frozen prior evaluator with new camera/pose roster, and separate actual held crease metric.
The prior source evaluator exact byte identity is verified; only stock-selected states changed via literal adapter.
"""
from pathlib import Path
import hashlib,sys,json,collections
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}');sys.path.insert(0,str(BASE))
from phase_roster import HELD,VIEWS,STOCK_STATES
import phase_export
def main():
 src=BASE/'evaluate.py';raw=src.read_bytes();assert hashlib.sha256(raw).hexdigest()=='25c0636e2547daa736d6a6388c54ff0b6c9749cc7a7f14445b87e36343e80999'
 old="if pose in ('rest','left_forward40','mixed_walk'):";text=raw.decode();assert text.count(old)==1;text=text.replace(old,'if pose in STOCK_STATES:')
 env={'__name__':'frozen_prior_evaluation','__file__':str(src)};exec(compile(text,str(src),'exec'),env);env.update(D=D,HELD=HELD,VIEWS=VIEWS,STOCK_STATES=STOCK_STATES);env['main']()
 # Additional predeclared comparative metric. Read actual exported GLB P in same native states.
 canon=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(canon/'base/qa'))
 from posed_glb import PosedGLB
 a=np.load(D/'private-native-source.npz');F=a['Skirt_F'];P=a['Skirt_P'];E=collections.defaultdict(list)
 for i,f in enumerate(F):
  for u,v in zip(f,np.roll(f,-1)):E[tuple(sorted((int(u),int(v))))].append(i)
 pairs=np.array([k for k in E.values()if len(k)==2])
 def turn(p):
  n=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-15);return np.degrees(np.arccos(np.clip(np.sum(n[pairs[:,0]]*n[pairs[:,1]],axis=1),-1.,1.)))
 fixed=turn(P)>=45.;assert fixed.any()
 m={k:PosedGLB(D/'private'/f'{k}.glb')for k in ('source','A','B')};ix={}
 for k in m:
  raw=np.load(D/'private'/f'{k}-rawmap.npz')['Skirt_raw'];ix[k]=np.unique(raw,return_index=True)[1]
 rec=[];pool={k:[]for k in ('A','B')}
 for pose in ('rest',*HELD):
  p={k:next(v.points[ix[k]] for v in model.parts(clip=None if pose=='rest'else pose,time=0 if pose=='rest'else 1.)if v.name.split('/')[0]=='Skirt')for k,model in m.items()};t=turn(p['source'])[fixed];row={'pose':pose}
  for k in ('A','B'):
   e=np.abs(turn(p[k])[fixed]-t);row[k]={'fold_turn_delta_p95_deg':float(np.percentile(e,95)),'mean_deg':float(e.mean())}
   if pose!='rest':pool[k].extend(e.tolist())
  rec.append(row)
 ev=json.loads((D/'evaluation.json').read_text());fresh=[r for r in ev['states']if r['pose']!='rest'];summary={}
 for k in ('A','B'):
  v=[r[k]for r in fresh];views=[z for q in v for z in q['views']if z['qualified']];summary[k]={'mean_unseen_RMS_mm':float(np.mean([z['unseen_RMS_mm']for z in v])),'opposite_face_occurrences':sum(z['opposite_facets']for z in v),'fold_turn_error_p95_deg':float(np.percentile(pool[k],95)),'mean_IoU':float(np.mean([z['iou']for z in views])),'fresh_new_contact_occurs':{n:sum(z['contacts'][n]['new']for z in v)for n in v[0]['contacts']}}
 A,B=summary['A'],summary['B'];gain=lambda k:1-B[k]/A[k]if A[k]>0 else None
 p={'RMS_gain':gain('mean_unseen_RMS_mm'),'opposing_occurrence_reduction':gain('opposite_face_occurrences'),'fold_angle_p95_gain':gain('fold_turn_error_p95_deg'),'IoU_change':B['mean_IoU']-A['mean_IoU']}
 gates={'G1':p['RMS_gain']>=.20,'G2':p['opposing_occurrence_reduction']>=.30 if p['opposing_occurrence_reduction']is not None else None,'G3':p['fold_angle_p95_gain']>=.20 if p['fold_angle_p95_gain']is not None else None,'G4':p['IoU_change']>=-.01 and all(B['fresh_new_contact_occurs'][n]<=A['fresh_new_contact_occurs'][n]for n in A['fresh_new_contact_occurs'])}
 out={'actual_source_rest_fixed_fold_edges':int(fixed.sum()),'per_pose':rec,'fresh_summary':summary,'relative_effect':p,'relative_gates':gates,'scope':'Fresh 4 actual native held peaks only for relative fold gain; absolute previous evaluation includes new angles at historically exposed rest. Prior evaluation contact-comparison shadow not applicable; its eight absolute gates still exact.'}
 (D/'phase-comparative.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
