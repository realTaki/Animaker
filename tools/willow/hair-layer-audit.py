"""Measure actual pairwise inter-lock crossings without assuming that
an individual closed primitive's clean topology implies layered clearance.
This reports intersections, including hidden roots, but exempts none.
"""
from pathlib import Path
import sys,json,numpy as np,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'))
from strict_crossing_gate import exact
from topology_gate import GLB
from hair_pose_manifest import manifest,read_pose
from concurrent.futures import ThreadPoolExecutor
asset_path=Path(sys.argv[1]);asset=GLB(asset_path);path=Path(sys.argv[2]);m,records=manifest(path.parent,asset_path);data=read_pose(path,m,records);locks=[m for m in data['meshes'] if m['kind']=='hair'];assert len(locks)==20
class Solid:
 def __init__(self,m):
  self.name=m['name'];self.v=np.asarray(m['positions'],float).reshape(-1,3);self.f=np.asarray(m['indices'],int).reshape(-1,3);t=self.v[self.f];self.lo=t.min(1);self.hi=t.max(1);self.blo=self.lo.min(0);self.bhi=self.hi.max(0);self.cent=t.mean(1)
  attrs=asset.sample(self.name,0)['attrs'];uv=np.array(asset.values(attrs['TEXCOORD_0']));assert len(uv)==len(self.v);self.root=(uv[self.f,1].mean(1)>.80) if self.name=='Inner scalp curtain' else (uv[self.f,1].mean(1)<.27)
  # Crown is scalp-mounted by construction, but still raw contact counted.
  if self.name=='Cream crown':self.root[:]=True
  self.outer=(np.sin(2*np.pi*uv[self.f,0]).mean(1)>.30) if self.name not in ('Cream crown','Inner scalp curtain') else np.zeros(len(self.f),bool)
solids=[Solid(m) for m in locks]
def pair(ab):
 a,b=ab;low=np.maximum(a.blo,b.blo);high=np.minimum(a.bhi,b.bhi)
 if np.any(low>high):return None
 i=np.flatnonzero(((a.hi>=low)&(a.lo<=high)).all(1));j=np.flatnonzero(((b.hi>=low)&(b.lo<=high)).all(1));
 if not len(i) or not len(j):return None
 V=np.concatenate([a.v,b.v]);F=np.concatenate([a.f[i],b.f[j]+len(a.v)]);select=np.arange(len(F))<len(i);chosen=select if len(i)<len(j) else ~select
 bad=exact(V,F,chosen);cross=bad[(bad[:,0]<len(i))&(bad[:,1]>=len(i))];
 if not len(cross):return None
 k=i[cross[:,0]];l=j[cross[:,1]-len(i)];roots=a.root[k]|b.root[l];outer=a.outer[k]&b.outer[l]
 return {'a':a.name,'b':b.name,'total':len(cross),'bothRoot':int((a.root[k]&b.root[l]).sum()),'oneRootOnly':int((a.root[k]^b.root[l]).sum()),'bothFree':int((~roots).sum()),'bothFreeOuterCandidate':int((~roots&outer).sum()),'bothFreePairs':[[int(x),int(y)] for x,y in zip(k[~roots],l[~roots])]}
with ThreadPoolExecutor(max_workers=3) as e:report=[v for v in e.map(pair,[(a,b) for i,a in enumerate(solids) for b in solids[i+1:]]) if v]
summary={k:sum(x[k] for x in report) for k in ['total','bothRoot','oneRootOnly','bothFree','bothFreeOuterCandidate']};print(data['pose'],data['t'],summary);print(sorted(({k:v for k,v in x.items() if k!='bothFreePairs'} for x in report),key=lambda x:-x['bothFreeOuterCandidate'])[:12]);Path(sys.argv[3]).write_text(json.dumps({'sha256':hashlib.sha256(asset.raw).hexdigest(),'pose':data['pose'],'time':data['t'],'scope':'Every pair of physically separate hair solids. Root classification uses actual longitudinal UV; outer candidate means both swept sections have outward sine angular UV, NOT visibility proof. No allowlist.','physicalSolids':len(solids),'pairsConsidered':len(solids)*(len(solids)-1)//2,'summary':summary,'pairs':report},indent=1)+'\n')
