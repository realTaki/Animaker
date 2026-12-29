"""Matched A/B chart-only shape estimation. Reuse frozen exact earlier shape family and objective."""
from pathlib import Path
import sys,hashlib,json,time
import numpy as np
D=Path(__file__).resolve().parent;BASE=Path('${ANIMAKE_ORIGINAL_SKIRT_STUDY}')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(BASE/'fit.py')=='8ac22df808936b03ea1f5f0d72cf5005450c1aaca1fcc4745073f3877d38dc69'
sys.path.insert(0,str(BASE))
from fit import family,matrices_objective
def prepare():
 old=np.load(BASE/'private-chart-fit-input.npz');phase=np.load(D/'private-phase-observations.npz');chart=np.load(D/'private-phase-chart.npz')
 ids=np.union1d(old['marks'],phase['marks']);assert len(ids)==205
 m={int(i):p for i,p in zip(old['marks'],old['mark_pos'])};m.update({int(i):p for i,p in zip(phase['marks'],phase['mark_pos'])})
 d={'marks':ids,'mark_pos':np.array([m[i]for i in ids]),'chart_A':chart['chart_A'],'chart_B':chart['chart_B']}
 d.update({n:old[n]for n in ('topU','topP','topI','hemU','hemP','hemI')})
 np.savez_compressed(D/'private-chart-fit-input.npz',**d)
 keep=~np.isin(old['marks'],phase['marks']);receipt={'fit_input_sha256':sha(D/'private-chart-fit-input.npz'),'keys':sorted(d),'same_observation_count':len(ids),'old_retained_unique':int(keep.sum()),'phase_unique':len(phase['marks']),'duplicate_ids_replaced_by_new_phase_triangulation':int((~keep).sum()),'actual_retained_2d_observations':int(old['visible'][:,keep].sum()+phase['visible'].sum()),'scope':'No source interior true geometry, native source shape P/N or held data; exact known original two boundaries, actual calibrated visible oracle 3D triangulated markers, chart only.'}
 (D/'fit-input-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
def main():
 a=np.load(D/'private-chart-fit-input.npz');assert set(a.files)=={'marks','mark_pos','chart_A','chart_B','topU','topP','topI','hemU','hemP','hemI'}
 receipt={}
 for k in ('A','B'):
  d={n:a[n]for n in a.files if not n.startswith('chart_')};d['chart']=a['chart_'+k]
  P0,B=family(d);X,Y=matrices_objective(d,P0,B);t=time.perf_counter();c=np.linalg.lstsq(X,Y,rcond=None)[0];s=time.perf_counter()-t;p=P0+B@c/1000;e=p[d['marks']]-d['mark_pos']
  receipt[k]={'marker_RMS_mm':float(np.sqrt(np.mean(np.sum(e*e,axis=1)))*1000),'marker_max_mm':float(np.linalg.norm(e,axis=1).max()*1000),'objective':float(np.sum((X@c-Y)**2)),'solve_s':s,'vector_coeffs':len(c)}
  np.savez_compressed(D/f'private-{k}.npz',P=p,coeff_mm=c)
 (D/'fit-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':
 if '--prepare'in sys.argv:prepare()
 else:main()
