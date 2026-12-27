"""Fixed post-hoc discrimination: same sparse support exact oracle projection,
vs observed tracks; correlation-aware grouped continuous chain. Private only.
No new tracking or source selection. Held data only after all solves freeze.
"""
from pathlib import Path
import os
import json,sys,ast,hashlib
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import Delaunay
from collections import defaultdict
sys.path.insert(0,os.environ['ANIMAKER_Q2_REPO'])
from base.fit.rest_handles import fit_handle_system
import cv2
D=Path(__file__).parent;R=Path(os.environ['ANIMAKER_Q2_TRUTH'])
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
oldf=D/'dense-track-prefit-frozen.json';old=json.loads(oldf.read_text())
oldr=D/'private-dense-correspondence-results.json';prior=json.loads(oldr.read_text())
assert prior['preEvaluationFrozenSHA']==sha(oldf)
rp=R/'dense_face_bare_chain/dense-camera-receipt.json';assert sha(rp)==old['sourceCameraReceiptSHA']
dr=json.loads(rp.read_text());meta={x['yaw_deg']:x for x in dr['views']}
assert not set((a,0)for a in meta)&set(map(tuple,dr['excluded_true_holdout']))
semfile=meta[0]['observation_files']['semantic_label'];assert sha(R/semfile['file'])==semfile['sha256']
sourceMask=np.array(Image.open(R/semfile['file']))==2
mask=nd.binary_fill_holes(nd.binary_closing(sourceMask,iterations=1));lab,n=nd.label(mask,np.ones((3,3),bool));cnt=np.bincount(lab.ravel());cnt[0]=0;mask=lab==np.argmax(cnt)
bbox=np.r_[np.where(mask)[1].min(),np.where(mask)[0].min(),np.where(mask)[1].max(),np.where(mask)[0].max()]
chs=Path(__file__).with_name('chart_hypothesis.py').read_text()
fc=next(q for q in ast.parse(chs).body if isinstance(q,ast.FunctionDef) and q.name=='make_chart')
exec(compile(ast.Module(body=[fc],type_ignores=[]),'<pure chart>', 'exec'),globals())
xy,F,tri,valid,lookup,chartmeta=make_chart(16);n=len(xy)
z0=old['genericInitialZPx'];assert z0==(bbox[2]-bbox[0])/2
p=np.array(old['sourceXY'])-320;si=tri.find_simplex(p);assert np.all(si>=0)and np.all(valid[si])
T=tri.transform[si];bc=np.einsum('nij,nj->ni',T[:,:2,:],p-T[:,2,:]);bc=np.c_[bc,1-bc.sum(1)];ix=lookup[tri.simplices[si]]
thresholds=old['frozenThresholds']
src=(D/'dense_track_fit.py').read_text()
# Same solver; one weight factor per source-track group. All thresholds,
# RBF geometry, regularization, bounds, fallback and endpoint solver fixed.
fc=next(q for q in ast.parse(src).body if isinstance(q,ast.FunctionDef)and q.name=='fit')
s=ast.get_source_segment(src,fc).replace("w=1/(1+(r['FB']/1.5)**2)","w=r.get('groupScale',1.)/(1+(r['FB']/1.5)**2)")
assert "groupScale" in s
exec(s,globals())
frozen={};zresults={}
END=['-90','-45','45','90']
def get(label,angles,only=None):
 return [{**q,'xy':np.array(q['xy'],float)}for a in angles for q in old['allTracks'][label][str(a)]if only is None or q['feature'] in only]
def weight0(q):return 1/(1+(q['FB']/1.5)**2)
def group(rows,scale):
 z=defaultdict(float)
 for q in rows:z[q['feature']]+=weight0(q)
 # Equal total evidence per observed track, distribute fixed confidence
 # among its correlated frames instead of counting every frame independent.
 return [{**q,'groupScale':scale/z[q['feature']]}for q in rows]
def solve(name,rows):
 s,z=fit(rows);zresults[name]=z
 frozen[name]={'observations':len(rows),'uniqueSourceFeatures':len(set(q['feature']for q in rows)),
  'viewCount':len(set(q['yaw']for q in rows)),'weightSum':sum(weight0(q)*q.get('groupScale',1.)for q in rows),'solver':s,'actualCandidateZ':None if z is None else z.tolist()}
 print(name,frozen[name]['observations'],frozen[name]['uniqueSourceFeatures'],s,flush=True)
# First two variants are still observed-only. Restrict intermediate source
# IDs to those actually participating at an endpoint, to isolate extra
# azimuth coverage from simply adding new source features.
label='chainIdentity'
end=get(label,END);ids=set(q['feature']for q in end)
scale=min(1.,sum(weight0(q)for q in end)/len(ids))
solve('observed-identity-endpoint-grouped',group(end,scale))
mid=get(label,old['allTracks'][label].keys(),ids)
solve('observed-identity-all-intermediate-same-features-grouped',group(mid,scale))
# Exact correspondence substitution on the previously frozen rows. It is
# knowingly oracle-only, including track points that are actually occluded.
# No new observation rows or true depth-target term; only destination x/y.
f=meta[0]['evaluation_only'];assert sha(R/f['file'])==f['sha256']
Z=np.asarray(np.load(R/f['file'])['depth'],float)*dr['scale']
srcij=np.floor(p+320).astype(int);zs=Z[srcij[:,1],srcij[:,0]];assert np.isfinite(zs).all()
def oracle(rows):
 out=[]
 for q in rows:
  k=q['feature'];a=np.deg2rad(q['yaw']);X,Y=p[k]
  out.append({**q,'xy':np.array([320+X*np.cos(a)-zs[k]*np.sin(a),320+Y])})
 return out
for label in ['chain','chainIdentity']:
 rows=get(label,END)
 solve('oracle-exact-same-'+label+'-endpoint-support',oracle(rows))
# Third oracle variant: same identity support at dense intermediate angles,
# equally weighted track groups, not all frames independent.
solve('oracle-exact-same-identity-intermediate-grouped',oracle(group(mid,scale)))
# Final capacity/coverage isolate: FIXED uniform grid of real front-
# visible semantic pixels, true endpoint projections only for actually
# visible corresponding points. More coverage but same chart, six RBF
# controls/regularization, and same total fit mass as grouped endpoint.
# Also test 12 controls using only this SAME dense oracle support.
orig_p,orig_bc,orig_ix=p,bc,ix
grid_points=np.array([[x+.5,y+.5]for y in range(0,640,6)for x in range(0,640,6)if sourceMask[y,x]])-320
sg=tri.find_simplex(grid_points);ok=sg>=0;ok[ok]&=valid[sg[ok]];p=grid_points[ok];sg=sg[ok]
T=tri.transform[sg];bc=np.einsum('nij,nj->ni',T[:,:2,:],p-T[:,2,:]);bc=np.c_[bc,1-bc.sum(1)];ix=lookup[tri.simplices[sg]]
ij=np.floor(p+320).astype(int);zg=Z[ij[:,1],ij[:,0]];assert np.isfinite(zg).all()
dense=[]
for a0 in END:
 a=int(a0);f=meta[a]['evaluation_only'];assert sha(R/f['file'])==f['sha256']
 gt=np.asarray(np.load(R/f['file'])['depth'],float)*dr['scale']
 f=meta[a]['observation_files']['semantic_label'];assert sha(R/f['file'])==f['sha256']
 sem=np.array(Image.open(R/f['file']));t=np.deg2rad(a)
 u=320+p[:,0]*np.cos(t)-zg*np.sin(t);v=p[:,1]+320;z=p[:,0]*np.sin(t)+zg*np.cos(t)
 q=np.floor(np.c_[u,v]).astype(int);inside=(q[:,0]>=0)&(q[:,0]<640)&(q[:,1]>=0)&(q[:,1]<640)
 vv=np.zeros(len(q),bool);qq=q[inside];zz=gt[qq[:,1],qq[:,0]]
 vv[inside]=(sem[qq[:,1],qq[:,0]]==2)&np.isfinite(zz)&(np.abs(zz-z[inside])<thresholds['posthocTrueVisibleDepthTolerancePx'])
 for k in np.flatnonzero(vv):dense.append(dict(yaw=a,feature=int(k),xy=np.array([u[k],v[k]]),FB=0.))
densemass=sum(weight0(q)*q.get('groupScale',1.)for q in group(end,scale))
densegroup=group(dense,densemass/len(set(q['feature'] for q in dense)))
fit12fallback=fit
src6=s.replace('[(4,3),(3,2)]','[(3,2)]');assert src6!=s
exec(src6,globals())
solve('oracle-dense-visible-grid-same-6-controls',densegroup)
fit=fit12fallback
solve('oracle-dense-visible-grid-12-fallback6-controls',densegroup)
p,bc,ix=orig_p,orig_bc,orig_ix
freeze=D/'dense-observability-prefit-frozen.json';freeze.write_text(json.dumps(frozen,indent=2))
# Actual held evaluation after all candidates fixed.
glob={'__file__':str(Path(__file__).with_name('chart_hypothesis.py')),'__name__':'__private_eval__'}
exec(chs.split('for h in [16,8]:')[0],glob)
assert np.array_equal(glob['make_chart'](16)[0],xy)
outputs={}
for name,z in zresults.items():
 if z is None:continue
 pp,tt,h=glob['glb_roundtrip'](D/('diagnostic-'+name+'.glb'),np.c_[xy,z],F,glob['scale'])
 outputs[name]={'sha':h,'topology':glob['topology'](pp,tt),'held':glob['eval_patch'](pp,tt)}
 print(name,outputs[name]['held']['summary'],outputs[name]['held']['visibleGTNearestMm'],flush=True)
report={'scope':'POSTHOC diagnosis, not reselected method. Same frozen 88 source RGB features, same endpoint/chain matches from previous experiment; same chart/coarse RBF model, confidence, regularization and thresholds. Exact oracle x/y substitutions retain every original endpoint row including actual occlusion and preserve stored FB weights. No true depth term or new row in fit. Grouped variant fixes per-track total weight equal and original endpoint-total weight scale; all intermediate matching positions restricted to actual same endpoint-contributing source IDs; repeated observations are not independent or equally upweighted. A final uniform visible-oracle front grid expands spatial coverage while preserving chart and total fit weight; same 6 controls and optionally 12 on exactly the same grid. All 11 held actual views untouched before candidate freeze. Private game sample only.',
 'sourcePrefitSHA':sha(oldf),'originalResultSHA':sha(oldr),'thisPrefitSHA':sha(freeze),'fits':frozen,'models':outputs}
out=D/'private-dense-observability-results.json';out.write_text(json.dumps(report,indent=2))
print('receipt',sha(out),flush=True)
