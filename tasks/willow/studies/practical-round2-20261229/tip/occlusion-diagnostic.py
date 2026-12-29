from pathlib import Path
import sys,argparse,json,hashlib
import numpy as np
from collections import Counter
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));sys.path.insert(0,str(D/'run/v5-witness-code'))
from posed_glb import PosedGLB,join
from render_views import Camera
from crossing_witness_visibility import OpaqueOrthographicView
from strict_crossing_gate import exact,cross_exact
P=argparse.ArgumentParser();P.add_argument('model');P.add_argument('output');P.add_argument('--held',action='store_true');arg=P.parse_args()
name='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
m=PosedGLB(arg.model);parts=list(m.parts());by={p.name:p for p in parts};A=by[name];t=np.array(next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if x['name']=='Cheek curl | viewer-right flared hook')['railStations'])
T=A.points[:len(t)*8].reshape(-1,8,3);trace=T[:,2,:].copy();trace[-1]=(T[-1,0]+T[-1,4])/2
ts=np.linspace(.69,1,81);q=np.stack([np.interp(ts,t,trace[:,i])for i in range(3)],axis=-1)
src=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'));ct=json.load(open(src));cameras={int(f):Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],size=(c['pixels'][1],c['pixels'][0]))for f,c in ct['cameras'].items()};obs=ct['local_terminal_guide']['observed_polyline_by_frame']
frames=ct['train']+(ct['held_tip_curve_and_mark_frames'] if arg.held else [])
P3,F3,owner=join(parts);names=[p.name for p in parts];oid=names.index(name);one=np.array([not p.two_sided for p in parts])[owner]
def points_at_vis(v,points):
 arr=v.cam(points);good=[];blocker=[];gap=[]
 for xy in arr:
  tile=tuple(np.floor(xy[:2]/v.tile).astype(int));ids=v.bins.get(tile,np.empty(0,int))
  if not len(ids):good.append(False);blocker.append('offscreen/no');gap.append(None);continue
  bary=v.bary(ids,xy);ok=(bary>=-1e-8).all(1)&(v.min[ids]<=xy[:2]+1e-8).all(1)&(v.max[ids]>=xy[:2]-1e-8).all(1)
  ids=ids[ok];bary=bary[ok]
  if not len(ids):good.append(False);blocker.append('unresolved');gap.append(None);continue
  z=np.einsum('ij,ij->i',bary,v.tr[ids,:,2]);front=z.max();ids2=ids[z>=front-.00025]
  same=np.any(v.owner[ids2]==oid) and (front-xy[2]<=.00025 and front-xy[2]>=-.00025)
  good.append(bool(same));blocker.append(names[v.owner[ids[z.argmax()]]]);gap.append(float((front-xy[2])*1000))
 return np.array(good),blocker,gap
def arclen(p,N=40):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))];a=np.linspace(0,d[-1],N);return np.stack([np.interp(a,d,p[:,i])for i in range(p.shape[1])],axis=-1)
def pathdist(a,b):
 v=np.diff(b,axis=0);u=a[:,None,:]-b[:-1][None,:,:];s=np.clip(np.sum(u*v,2)/np.maximum(np.sum(v*v,1),1e-15),0,1)
 return np.linalg.norm(u-s[...,None]*v,axis=2).min(1)
def score(a,b):
 aa=arclen(a);bb=arclen(b);v=np.r_[pathdist(aa,b),pathdist(bb,a)];return float(np.sqrt(np.mean(v*v))),float(np.quantile(v,.95))
vrows=[]
for f in frames:
 c=cameras[f];v=OpaqueOrthographicView(P3,F3,owner,c,one,cover_margin_m=.00025)
 O=np.array(obs[str(f)]);s=c(q)[:,:2];rms,p95=score(s,O);tipErr=float(np.linalg.norm(s[-1]-O[-1]));startErr=float(np.linalg.norm(s[0]-O[0]))
 vis,block,gaps=points_at_vis(v,q);vtip,btip,gtip=points_at_vis(v,T[-1])
 tp=c(T[-1])[:,:2];vrows.append({'frame':f,'role':'held' if f in ct['held_tip_curve_and_mark_frames']else'fit','curve_rms_px':rms,'curve_p95_px':p95,'start_error_px':startErr,'tip_error_px':tipErr,'trace_actual_visible_samples':int(vis.sum()),'trace_samples':len(vis),'terminal_visible_vertices':int(vtip.sum()),'closest_visible_terminal_error_px':float(np.linalg.norm(tp[vtip]-O[-1],axis=1).min())if vtip.any()else None,'source_guide_start_owner':block[0],'source_tip_owner':block[-1],'source_guide_start_gap_mm':gaps[0],'source_tip_gap_mm':gaps[-1], 'all_nonvisible_projected_owner_counts':dict(Counter(b for j,b in enumerate(block)if not vis[j])), 'qualified_external_owner_blocker_count':dict(Counter(b for j,b in enumerate(block)if not vis[j] and gaps[j] is not None and gaps[j]>.25 and b!=name)), 'own_surface_occluded_count':sum(not vis[j] and b==name and gaps[j] is not None and gaps[j]>.25 for j,b in enumerate(block)), 'sampleVisibilityDetails':[{'t':float(ts[j]),'visible':bool(vis[j]),'nearestOpaqueOwner':b,'depthGapMm':gaps[j]}for j,b in enumerate(block)]})
# Exact actual local selected face pairs in each native pose.
contacts={}
for clip,time in [(None,0),('Willow_idle_turn_demo',1.),('Willow_idle_turn_demo',3.)]:
 parts0=list(m.parts(clip=clip,time=time));a=next(z for z in parts0 if z.name==name);aT=a.points[a.triangles];la,ha=aT.min(1),aT.max(1)
 other=[];selfn=len(exact(a.points,a.triangles,np.ones(len(a.triangles),bool)))
 for b in parts0:
  if b.name==name:continue
  bT=b.points[b.triangles];lb,hb=bT.min(1),bT.max(1)
  ma=((ha>=lb.min(0))&(la<=hb.max(0))).all(1);mb=((hb>=la.min(0))&(lb<=ha.max(0))).all(1)
  if not ma.any()or not mb.any():continue
  pairs=cross_exact(a.points,a.triangles,b.points,b.triangles,selected_a=ma,selected_b=mb)
  if len(pairs):other.append({'name':b.name,'kind':'hair'if b.name.startswith('Willow hair v2 |')else'host','count':len(pairs),'firstPairIds':pairs[:8].tolist()})
 contacts[f'{clip or "rest"}@{time}']={'strict_self':selfn,'host':sum(x['count']for x in other if x['kind']=='host'),'hair':sum(x['count']for x in other if x['kind']=='hair'),'groups':other}
reply={'sha256':hashlib.sha256(Path(arg.model).read_bytes()).hexdigest(),'source_table_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'train_only':not arg.held,'trace':'Exact native front u=.5 (column2), t=.69→1 terminal midpoint. Physical on existing triangulated chart, except terminal midpoint actual edge center; no native painted crease point identity.', 'rows':vrows,'native_contacts':contacts}
Path(arg.output).write_text(json.dumps(reply,indent=2))
for r in vrows:print(r['frame'],r['role'],*[round(r[x],2)for x in ['tip_error_px','start_error_px','curve_rms_px','curve_p95_px']],r['trace_actual_visible_samples'],'/',r['trace_samples'],r['terminal_visible_vertices'],'tip visible vertices',r['source_tip_owner'])
print(contacts)
