"""Small actual read-only code audit: independent world-ray geometry for selected witnesses.
No new fit or whole-context run; exact role proof on fixed first/middle/last
exposed witness and one first covered segment per supplied camera/pose.
"""
from pathlib import Path
import sys,json,hashlib,numpy as np
from crossing_witness_visibility import OpaqueOrthographicView,RAY_NUM_M,BARY_NUM,PARAM_NUM
repo,role,study=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'));from posed_glb import PosedGLB,join;from render_views import Camera
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();receipt=json.load(open(study/'result.json'));model=PosedGLB(role/'willow-r2-v3.glb');assert sha(role/'willow-r2-v3.glb')==receipt['modelSHA'];camera=receipt['camera'];checks=[]
# Independent ray plane intersection and 3D barycentric coordinate formula;
# no projected-basis interpolation or view bin used in the actual validation.
def world_ray_geometry(P,F,cam,one):
 t=P[F];e=t[:,1]-t[:,0];g=t[:,2]-t[:,0];n=np.cross(e,g);den=n@cam.axes[2];pp=cam(P)[F][:,:,:2];mn=pp.min(1);mx=pp.max(1);valid=(abs(den)>1e-12/(cam.size[0]/cam.span)**2)&((den>0)|~one);ee=np.einsum('ij,ij->i',e,e);gg=np.einsum('ij,ij->i',g,g);eg=np.einsum('ij,ij->i',e,g);det=ee*gg-eg*eg;valid&=det>0
 def get(ids,p):
  d=np.einsum('ij,ij->i',n[ids],t[ids,0]-p)/den[ids];q=p+d[:,None]*cam.axes[2]-t[ids,0];qe=np.einsum('ij,ij->i',q,e[ids]);qg=np.einsum('ij,ij->i',q,g[ids]);u=(gg[ids]*qe-eg[ids]*qg)/det[ids];v=(ee[ids]*qg-eg[ids]*qe)/det[ids];return np.c_[1-u-v,u,v],d
 def candidates(seg):
  proj=cam(seg)[:,:2];lo,hi=proj.min(0),proj.max(0);return np.flatnonzero(valid&((mn<=hi+1e-9)&(mx>=lo-1e-9)).all(1))
 return get,candidates
for info in receipt['poses']:
 pose=info['pose'];parts=list(model.parts(clip=info['clip'],time=info['time']));names=[p.name for p in parts];P,F,owner=join(parts);one=np.array([not p.two_sided for p in parts])[owner]
 base=study/'private';pv=base/f'{pose}-visible-actual-witnesses.json';pz=base/f'{pose}-segments.npz';assert sha(pv)==receipt['privateEvidenceHashes'][pv.name]and sha(pz)==receipt['privateEvidenceHashes'][pz.name];vis=json.load(open(pv));z=np.load(pz);segments=z['segments_m'];pairs=z['face_pairs_global']
 for yaw in camera['yaws']:
  cam=Camera(camera['target_m'],camera['picture_height_m'],yaw,0,size=(camera['pixels'][1],camera['pixels'][0]));get,candidates=world_ray_geometry(P,F,cam,one);rows=vis['views'][str(yaw)];assert rows
  for ix in sorted(set([0,len(rows)//2,len(rows)-1])):
   r=rows[ix];p=np.asarray(r['actualWitnessM'],float);ids=candidates(np.array([p,p]));w,gap=get(ids,p);m=(w>=-BARY_NUM).all(1);assert m.any();best=float(gap[m].max());ties=ids[m&(best-gap<=RAY_NUM_M)];target=pairs[r['pairIndex']];assert set(ties)&set(target);assert names[owner[int(ties.min())]]==r['frontmostOwner'];assert set(names[i]for i in owner[ties])==set(r['tiedOwners']);assert abs(best-r['nearestGapM'])<1e-9
   e=float(np.max(np.abs(cam(p[None])[0,:2]-r['xy_px'])));assert e<1e-9;checks.append({'pose':pose,'yaw':yaw,'type':'exposed_probe','pairIndex':r['pairIndex'],'independentGapErrorM':abs(best-r['nearestGapM']),'independentPixelReprojectionErrorPx':e,'frontmostOwnerExact':True})
  # First actually covered segment from earlier immutable posed contact arrays.
  # Verify full interval coverage using direct world-plane endpoints + each
  # triangle's 3-D bary/depth affine inequalities, then an independent sweep.
  tool=OpaqueOrthographicView(P,F,owner,cam,one,cover_margin_m=receipt['coverGapM']);pi=next(i for i in range(len(segments))if tool.report(segments[i],pairs[i])['state']=='covered');s=segments[pi];ids=candidates(s);w0,g0=get(ids,s[0]);w1,g1=get(ids,s[1]);intervals=[]
  for a,b,g,h in zip(w0,w1,g0,g1):
   lo,hi=0.,1.
   for x,y,limit in zip([*a,g],[*b,h],[-BARY_NUM]*3+[receipt['coverGapM']]):
    dv=y-x
    if abs(dv)<1e-15:
     if x<limit:lo=np.inf;break
    elif dv>0:lo=max(lo,(limit-x)/dv)
    else:hi=min(hi,(limit-x)/dv)
    if hi<lo:break
   if hi>=lo and np.isfinite([hi,lo]).all():intervals.append((lo,hi))
  end=0.;maxgap=0.
  for lo,hi in sorted(intervals):
   maxgap=max(maxgap,lo-end)
   if lo>end+PARAM_NUM:break
   end=max(end,hi)
   if end>=1-PARAM_NUM:break
  assert end>=1-PARAM_NUM and maxgap<=PARAM_NUM;checks.append({'pose':pose,'yaw':yaw,'type':'covered_probe','pairIndex':pi,'completeContinuousCoverageIndependent':True,'maxParameterGap':maxgap})
rec={'scope':'Independent small actual validation, not a second complete role audit: three deterministic exposed exact-ray probes (first/middle/last) and first covered segment per pose/camera; world ray-plane equation and physical 3D barycentric membership over all eligible projected candidate triangles; full conservative interval cover independently confirmed. No rendering/geometry changes/source inference.','originalReceiptSHA':sha(study/'result.json'),'checked':len(checks),'exposed':sum(q['type']=='exposed_probe'for q in checks),'covered':sum(q['type']=='covered_probe'for q in checks),'allPassed':True,'checks':checks}
(study/'independent-probe-receipt.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n');print({k:v for k,v in rec.items()if k!='checks'})
