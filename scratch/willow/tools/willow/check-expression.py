"""Actual posed POSITION of a portable GLB, including cavity material seams.
No allowlist; check the whole head at endpoints and midpoint, all mouth-domain
against the entire head for other weights; all two cavity surfaces/their seams.
"""
import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import exact,cross_exact
out=Path(sys.argv[1])
def run(k):
 d=json.loads((out/f'joy-{k}.json').read_text()); parts={m['name']:(np.array(m['positions']).reshape(-1,3),np.array(m['indices']).reshape(-1,3)) for m in d['meshes']}
 h=parts['Explicit_low_polygon_head'];l=parts['Mouth_inner_lip_rim'];p=parts['Mouth_pink_cavity'];teeth=parts['Mouth_upper_tooth_band']
 def boundary(points,tri):
  e=Counter(tuple(sorted((int(f[i]),int(f[(i+1)%3])))) for f in tri for i in range(3))
  return np.unique([i for edge,c in e.items() if c==1 for i in edge])
 def minarea(parts):
  return min(float(np.linalg.norm(np.cross(x[f[:,1]]-x[f[:,0]],x[f[:,2]]-x[f[:,0]]),axis=1).min()) for x,f in parts)
 bd=boundary(*h)
 # Both sides of every actual shared material edge must coincide on the
 # exported deformed surface. Collar generated with outer72 + inner72.
 assert len(l[0])==144 and len(boundary(*l))==144
 hl=float(cKDTree(h[0][bd]).query(l[0][:72])[0].max())
 p_boundary=p[0][boundary(*p)];t_boundary=teeth[0][boundary(*teeth)]
 lp=float(cKDTree(np.vstack((p_boundary,t_boundary))).query(l[0][72:])[0].max())
 pl=float(cKDTree(np.vstack((l[0][72:],t_boundary))).query(p_boundary)[0].max())
 tl=float(cKDTree(np.vstack((l[0][72:],p_boundary))).query(t_boundary)[0].max())
 assert max(hl,lp,pl,tl)<2e-7,(hl,lp,pl,tl)
 roi=(h[0][h[1],1].mean(1)>1.467)&(h[0][h[1],1].mean(1)<1.566)&(h[0][h[1],2].mean(1)>.077)
 chosen=np.ones(len(h[1]),bool) if k in (0,4,8) else roi
 x=exact(*h,chosen);a=exact(*l,np.ones(len(l[1]),bool));b=exact(*p,np.ones(len(p[1]),bool));c=exact(*teeth,np.ones(len(teeth[1]),bool))
 hl_bad=cross_exact(*h,*l,selected_a=roi);hp_bad=cross_exact(*h,*p,selected_a=roi);ht_bad=cross_exact(*h,*teeth,selected_a=roi)
 lp_bad=cross_exact(*l,*p);lt_bad=cross_exact(*l,*teeth);pt_bad=cross_exact(*p,*teeth)
 counts=dict(head=len(x),rim=len(a),cavity=len(b),teeth=len(c),head_rim=len(hl_bad),head_cavity=len(hp_bad),head_teeth=len(ht_bad),rim_cavity=len(lp_bad),rim_teeth=len(lt_bad),cavity_teeth=len(pt_bad))
 outrow={'weight':d['weight'],'strictPairs':counts,'skinRimSeparationM':hl,'rimAndCavitySeparationM':max(lp,pl,tl),'minDoubleTriangleArea':minarea((h,l,p,teeth)),'actualLipWidthM':float(np.ptp(l[0][:72,0])),'actualLipHeightM':float(np.ptp(l[0][:72,1]))}
 print(json.dumps(outrow),flush=True)
 return outrow
with ThreadPoolExecutor(max_workers=2) as pool: report=list(pool.map(run,range(9)))
(out/'expression-gate.json').write_text(json.dumps(report,indent=2)+'\n')
assert all(not any(x['strictPairs'].values()) and x['minDoubleTriangleArea']>1e-13 for x in report)
assert report[8]['actualLipHeightM']>5*report[0]['actualLipHeightM']

# Exact cross-primitive tests in actual moving coordinates, with conservative
# overlap-only AABB filtering. The mouth ROI is selected in anatomical rest
# space, not from a static camera or from world Y during a turn.
combined=[]
for f in sorted(out.glob('coupled-*.json')):
 d=json.loads(f.read_text());parts=d['parts'];face=[m for m in parts if not m['hair']];locks=[m for m in parts if m['hair']]
 assert len(face)==4 and len(locks)==20
 def pack(m):
  x=np.array(m['positions']).reshape(-1,3);idx=np.array(m['indices']).reshape(-1,3);r=np.array(m['rest']).reshape(-1,3);t=x[idx]
  sel=np.ones(len(idx),bool)
  if m['name']=='Explicit_low_polygon_head':
   c=r[idx].mean(1);sel=(abs(c[:,0])<.077)&(c[:,1]>1.475)&(c[:,1]<1.566)&(c[:,2]>.085);assert sel.any()
  return x,idx,sel,t.min(1),t.max(1)
 counts={}
 for item in face:
  x,fx,sx,lo,hi=pack(item)
  for lock in locks:
   y,fy,sy,yl,yh=pack(lock);low=np.maximum(lo[sx].min(0),yl.min(0));high=np.minimum(hi[sx].max(0),yh.max(0))
   if np.any(low>high):continue
   a=sx&((hi>=low)&(lo<=high)).all(1);b=sy&((yh>=low)&(yl<=high)).all(1)
   if not a.any() or not b.any():continue
   z=cross_exact(x,fx,y,fy,selected_a=a,selected_b=b)
   if len(z):counts[item['name']+' | '+lock['name']]=len(z)
 row={'pose':d['pose'],'time':d['time'],'joy':1,'physicalMouthAndHairCrossPairs':counts};combined.append(row);print(json.dumps(row),flush=True)
assert len(combined)==3 and all(not row['physicalMouthAndHairCrossPairs'] for row in combined),combined
(out/'expression-coupled-gate.json').write_text(json.dumps(combined,indent=2)+'\n')
