"""Describe the exact remaining hair/head crossing pairs by actual export
ring coordinates and physical cranium region; this is not an allowlist.
"""
from pathlib import Path
import sys,json,numpy as np,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'base/qa'))
from strict_crossing_gate import exact
from topology_gate import GLB
from hair_pose_manifest import manifest,read_pose
p=Path(sys.argv[1]);asset=GLB(p);pose_path=Path(sys.argv[2]);m,records=manifest(pose_path.parent,p);d=read_pose(pose_path,m,records);head=next(m for m in d['meshes'] if m['kind']=='head');locks=[m for m in d['meshes'] if m['kind']=='hair'];report={}
def packed(m):
 v=np.asarray(m['positions'],float).reshape(-1,3);r=np.asarray(m['rest'],float).reshape(-1,3);f=np.asarray(m['indices'],int).reshape(-1,3);t=v[f];return v,r,f,t.min(1),t.max(1)
v,r,f,lo,hi=packed(head)
for hair in locks:
 u,s,g,ll,hh=packed(hair);low=np.maximum(lo.min(0),ll.min(0));high=np.minimum(hi.max(0),hh.max(0));ii=np.flatnonzero(((hi>=low)&(lo<=high)).all(1));jj=np.flatnonzero(((hh>=low)&(ll<=high)).all(1));
 if not len(ii) or not len(jj):continue
 F=np.concatenate([f[ii],g[jj]+len(v)]);V=np.concatenate([v,u]);selected=np.arange(len(F))>=len(ii);bad=exact(V,F,selected);cross=bad[(bad[:,0]<len(ii))&(bad[:,1]>=len(ii))];
 if not len(cross):continue
 i=ii[cross[:,0]];j=jj[cross[:,1]-len(ii)];h=r[f[i]].mean(1);q=s[g[j]].mean(1)
 sample=asset.sample(hair['name'],0);uv=np.array(asset.values(sample['attrs']['TEXCOORD_0']));assert len(uv)==len(u);t=uv[g[j],1].mean(1)
 # Long swept meshes anchor the first 27% to Head (hair chain starts .27).
 # Curtain has inverse longitudinal param, closed at v=1 on the crown.
 # Short fringe roots only the first 30%; do not exempt the swept tip.
 isCurtain=hair['name']=='Inner scalp curtain'; isShort='fringe' in hair['name'] or 'temple rim' in hair['name'] or 'cowlick' in hair['name']
 root=t>.80 if isCurtain else t<(.30 if isShort else .27)
 # A physical scalp crown/back/temple region, rather than all non-front
 # triangles. No exemptions are removed; bins diagnose remaining overlaps.
 scalp=(h[:,1]>1.655)|((h[:,2]<.025)&(h[:,1]>1.55))|((np.abs(h[:,0])>.105)&(h[:,1]>1.575))
 bins={'rootAndScalp':int((root&scalp).sum()),'rootOnly':int((root&~scalp).sum()),'scalpOutsideRoot':int((~root&scalp).sum()),'outsideBoth':int((~root&~scalp).sum())}
 report[hair['name']]={'pairs':len(cross),'bins':bins,'tRange':[float(t.min()),float(t.max())],'headCentroidBoundsM':[h.min(0).tolist(),h.max(0).tolist()],'candidateRootPairs':[[int(i[k]),int(j[k])] for k in np.flatnonzero(root&scalp)],'otherPairs':[[int(i[k]),int(j[k])] for k in np.flatnonzero(~(root&scalp))]}
 print(hair['name'],len(cross),bins,report[hair['name']]['tRange'],flush=True)
json.dump({'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'regionRule':'Diagnostic roots t<.27 for long sweeps; t<.30 for fringe; t>.80 for curtain; physical crown/back/temple independently computed on real cranium triangle centroids. No allowed or removed pairs.','report':report},open(sys.argv[3],'w'),indent=2)
