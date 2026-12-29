"""Descriptive source-visible support diagnostic only, after first candidate freeze."""
import importlib.util,numpy as np,json,sys
from pathlib import Path
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);spec=importlib.util.spec_from_file_location('old',O/'fit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);o=m.Obs();rig=np.load(O/'observation/rig-only.npz');names=rig['joints'].tolist();p=rig['bind'][:,:3,3]-rig['origin'];j=[p[names.index(x)]for x in ('UpperArm_L','LowerArm_L','Hand_L')];x=np.linspace(o.cuts[0],o.cuts[1],9);h=o.support(x);r=(h[:,::2]+h[:,1::2])*.5;actualcenter=(h[:,::2]-h[:,1::2])*.5;centers=[]
for t in x:
 a,b=(j[0],j[1])if t<=0 else (j[1],j[2]);z=a+(b-a)*(t-a[0])/(b[0]-a[0]);centers.append(z[1:])
off=actualcenter-np.asarray(centers)@o.axes[::2].T
z={'scope':'Read-only source-visible training support and known same source rig centerline, posthoc descriptive separate, not a new fit/gate.','max_abs_actual_support_midpoint_minus_native_rig_mm':float(np.abs(off).max()*1000),'mean_abs_offset_mm':float(np.mean(np.abs(off))*1000),'mean_crosssection_halfwidth_ratio_max_min':float(np.mean(r.max(1)/r.min(1))),'max_crosssection_halfwidth_ratio':float(np.max(r.max(1)/r.min(1))),'per_station_observed_halfwidth_mm':(r*1000).tolist(),'per_station_midpoint_minus_rig_mm':(off*1000).tolist()}
(D/'observed-shape-diagnostic.json').write_text(json.dumps(z,indent=2)+'\n')
