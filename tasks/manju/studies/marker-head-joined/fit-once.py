"""Run one actual joined head using fixed marker yaw, frozen train only."""
from pathlib import Path
import importlib.util,json,sys,hashlib,time,warnings
import numpy as np
D=Path(__file__).resolve().parent;P=D/'pinned'
assert not (D/'fit-started.json').exists(), 'frozen one candidate; no rerun'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pre=json.loads((D/'preflight.json').read_text())
assert pre['qualification']=='pass'
assert sha(D/'acquisition.npz')==pre['acquisition_sha256']
a=np.load(D/'acquisition.npz')
assert a['trust'].sum()==166
cfg=pre['global_alignment'];H=pre['height_px'];top=pre['crown_common_raw_crop_y']
ids=pre['frame_split']['train']; assert len(ids)==21 and set(ids).isdisjoint(pre['frame_split']['shape_only_held'])
ya=a['yaw'][ids];assert np.isfinite(ya).all() and a['trust'][ids].all()
mi={int(i):m for i,m in zip(a['frames'],a['mask']) if int(i) in ids}
front,back,foot,chin=(pre['neck_limits_head_relative'][k] for k in ('front','back','foot','chin'))
sl=-(cfg['axis']+cfg['rigid_x_offset_px']*np.cos(np.radians(ya)))
masks=[mi[i][top:top+int(np.ceil(foot))+2] for i in ids]
assert all(m.any() and m.shape==(int(np.ceil(foot))+2,620) for m in masks)
# Source fingerprint locks exactly selected files whose modules can be imported.
sourcefiles={str(p.relative_to(D)):sha(p)for p in sorted(P.rglob('*.py'))}
receipt={'train':ids,'held_never_given_to_fit':pre['frame_split']['shape_only_held'],'protocolSHA':sha(D/'protocol.md'),'preflightSHA':sha(D/'preflight.json'),'acquisitionSHA':sha(D/'acquisition.npz'),'driverSHA':sha(Path(__file__)),'pinnedSourceSHA256':sourcefiles,'pr7':'13e838003ec29e7d9b65454cd333fbc4415dcca3','pr14':'bc788d5c90b3716518ab97450f881aae9d00f459','iterations':{'fit_steps_max':20,'settle_max_nfev':12,'independent_neck_algorithm':'exact 8 support regrowth passes'},'startUTC':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
(D/'fit-started.json').write_text(json.dumps(receipt,indent=2)+'\n')
warnings.filterwarnings('error',category=RuntimeWarning)
spec=importlib.util.spec_from_file_location('q2e15',P/'researches/Q2/e15/run.py');q=importlib.util.module_from_spec(spec);sys.modules[spec.name]=q;spec.loader.exec_module(q)
from head_neck import Neck,closed_surface,head_samples,read_neck,JoinedHead,settle
from outline_surface import feature_smoothing,fit
t=time.monotonic()
neck,nr=read_neck(masks,ya,sl,chin,front,back,H)
assert np.isfinite(neck.q).all() and nr['rows used']>100 and np.isfinite(nr['mean error, % of height'])
assert np.all(np.array(neck.at(np.linspace(back-.1*H,foot,20))[1:])>1)
print('actual neck independently read',neck.q,nr,flush=True)
s=closed_surface(H,cfg['surface_center_z_px'])
samples=[head_samples(m,tt,xx,neck,1.01*H,H//62) for m,tt,xx in zip(masks,ya,sl)]
assert all(np.isfinite(v[k]).all() for pair in samples for v in pair for k in ('at','low','high','low_weight','high_weight'))
assert all(sum(np.count_nonzero(v[k]>0) for v in pair for k in ('low_weight','high_weight'))>20 for pair in samples)
up,turn=feature_smoothing(s,q.drawn.NOSE['Manju'],(.01,.02))
r,end,shift,error=fit(s,s.ball(.40),[(float(x),0)for x in ya],samples,smooth_up=up,smooth_round=turn,skip=q.shape.is_ear(s,q.drawn.EARS['Manju'],50,135),care=q.shape.is_nose(s,q.drawn.NOSE['Manju']),move=None,steps=20)
assert np.isfinite(r).all() and np.array_equal(end,ya) and np.all(shift==0)
m=JoinedHead(s,r,neck,foot)
print('fixed camera radius fitting finished',r.shape,'error',error,'seconds',time.monotonic()-t,flush=True)
# Exactly one coupled settle (upstream 12 evaluations maximum).
joined=settle(m,masks,ya,sl,front,back)
assert np.isfinite(joined.neck.q).all()
grid,norm=joined.mesh(72,72)
assert np.isfinite(grid).all() and np.isfinite(norm).all()
half,root=joined.root(72)
assert np.isfinite(root).all()
np.savez_compressed(D/'editable-controls.npz',r=r,up=s.up,turn=s.round,centre=s.centre,neck_q=joined.neck.q,neck_mid=joined.neck.mid,round_by=joined.round_by,root_half_angles=half,root_up=root,foot=foot,H=H)
# Actual ordinary standard GLB, no pigment or shader workaround.
v,F,rep=q.export(joined,D/'marker-head-joined.glb',None)
print('actual GLB report',rep,flush=True)
out={**receipt,'modelSHA256':sha(D/'marker-head-joined.glb'),'editableControlsSHA256':sha(D/'editable-controls.npz'),'initialNeckReport':nr,'initialNeckQ':neck.q.tolist(),'finalNeckQ':joined.neck.q.tolist(),'round_by':list(joined.round_by),'radius_min_max_px':[float(r.min()),float(r.max())],'radius_data_shape':list(r.shape),'weighted_fit_error_percent':error,'actual_file_report':rep,'seconds':time.monotonic()-t}
(D/'fit-result.json').write_text(json.dumps(out,indent=2)+'\n')
