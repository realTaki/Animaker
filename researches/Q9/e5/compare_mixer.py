"""Compare direct binary evaluator with actual stock Three.js Node Mixer sample points."""
import argparse,json
from pathlib import Path
import numpy as np
from verify_native import GLB,save
p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--exported',type=Path,required=True);p.add_argument('--mixer',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();g={'A-native.glb':GLB(a.native),'B-compat.glb':GLB(a.exported)};r=json.loads(a.mixer.read_text());out={'threeRevision':r['threeRevision'],'scope':r['scope'],'rows':[]};all_errors=[];miss=[]
for x in r['rows']:
 m=g[x['file']];w,v=m.matrices(x['clip'],x['sourceSeconds']);errs=[];part_errors={}
 for name,s in x['parts'].items():
  if name not in m.meshes:miss.append([x['file'],name]);continue
  P,_=m.posed(m.meshes[name],w,v)
  e=np.linalg.norm(P[s['indices']]-np.asarray(s['points']),axis=1)*1000
  errs.extend(e.tolist());part_errors[name]=float(e.max())
 all_errors.extend(errs)
 out['rows'].append({'file':x['file'],'clip':x['clip'],'sourceSeconds':x['sourceSeconds'],'points':len(errs),'max_mm':max(errs,default=0.),'rms_mm':float(np.sqrt(np.mean(np.asarray(errs)**2))) if errs else None,'part_max_mm':part_errors})
out['missed_names']=sorted(set(map(tuple,miss)));out['point_count']=len(all_errors);out['max_mm']=max(all_errors);out['rms_mm']=float(np.sqrt(np.mean(np.asarray(all_errors)**2)));save(a.output,out)
