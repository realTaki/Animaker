"""The actual source/opaque native per-owner fixed distal regions; train/held separate."""
from pathlib import Path
import sys,json,argparse,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,distance_transform_edt
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('out');p.add_argument('--held',action='store_true');a=p.parse_args();src=D/a.model;m=PosedGLB(src);parts=list(m.parts());names=[x.name for x in parts];P,F,O=join(parts);by={x.name:x for x in parts};plan=json.load(open(D/'ear-group/plan.json'));ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));qual=json.load(open(D/'ear-group/qualified-training-observations.json'));source=json.load(open(D/'ear-group/observations.json'));obs0=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/observations.json')));tag={'broad':'temple_front_blade_tip','spike':'ear_front_small_spike_tip'};own={k:v['native']for k,v in plan['owners'].items()};own['hook']='Willow hair v2 | Cheek curl | viewer-right flared hook/0'
frames=plan['training']+(plan['held_by_fit']if a.held else[]);result=[]
def counts(s,v):
 x=int((s&v).sum());y=int(s.sum());z=int(v.sum());return {'source_pixels':y,'native_pixels':z,'intersection':x,'IoU':x/max(y+z-x,1),'source_coverage':x/max(y,1),'native_precision':x/max(z,1)}
for f in frames:
 b=ct['cameras'][str(f)];cam=Camera(b['target_m'],b['picture_height_m'],b['yaw_deg'],b['pitch_deg'],size=(b['pixels'][1],b['pixels'][0]));h,w,near=raster(cam(P),F,cam.size,np.array([not q.two_sided for q in parts])[O]);owner=O[np.maximum(h,0)];r={'frame':f,'role':'held'if f in plan['held_by_fit']else'train','owners':{}};unionSource=np.zeros(cam.size,bool);unionNative=np.zeros(cam.size,bool);source_masks={};native_masks={};rends={}
 for k in ['broad','spike']:
  q=source['frames'][str(f)][k];n=own[k];p0=by[n].points;pH=(p0[-10]+p0[-6])/2;tip=np.asarray(qual[k]['source_tip_m']);proj=cam(pH[None])[0];observed=obs0['positions'][str(f)].get(tag[k]);
  if q is None:assert observed is None;r['owners'][k]={'source_unavailable':True,'native_tip_px':proj[:2].tolist()};continue
  assert observed is not None;top=tip.copy();top[1]+=.001*plan['owners'][k]['qualified_delta_mm'][-1];yy,xx=np.mgrid[:cam.size[0],:cam.size[1]];pol=np.asarray(q['left']+q['right']);lo=pol[:,0].min()-8;hi=pol[:,0].max()+8;roi=(yy+.5>=cam(top[None])[0,1])&(yy+.5<=cam(tip[None])[0,1]+3)&(xx+.5>=lo)&(xx+.5<=hi)
  im=Image.new('1',(cam.size[1],cam.size[0]));ImageDraw.Draw(im).polygon([tuple(x)for x in q['left']+list(reversed(q['right']))],fill=1);s=np.array(im,bool)&roi;oid=names.index(n);v=(h>=0)&(owner==oid)&roi;ih,iw,iz=raster(cam(p0),by[n].triangles,cam.size,not by[n].two_sided);solo=(ih>=0)&roi;rends[k]=(ih,iz);source_masks[k]=s;native_masks[k]=v;unionSource|=s;unionNative|=v
  e=s&~binary_erosion(s);vEdge=v&~binary_erosion(v);err=float(np.linalg.norm(proj[:2]-observed));
  occ=s&solo&~v;blocks=Counter(names[i]for i in owner[occ]);missing=s&~solo;other=Counter(names[i]for i in owner[missing&(h>=0)]);r['owners'][k]={**counts(s,v),'physical_shell_coverage':int((s&solo).sum())/max(s.sum(),1),'projected_tip_px':proj[:2].tolist(),'source_tip_px':observed,'tip_error_px':err,'boundary_symmetric_mean_px':float((distance_transform_edt(~e)[vEdge].mean()+distance_transform_edt(~vEdge)[e].mean())/2)if vEdge.any()else None,'actual_shell_occluder_px':dict(blocks),'native_missing_shell_relevant_front_owners':dict(other)}
 if len(rends)==2:
  pair={}
  for k,j in [('broad','spike'),('spike','broad')]:
   sk=source_masks[k]&~source_masks[j];a0,z0=rends[k];a1,z1=rends[j];n0=sk&(a0>=0)&(a1>=0);viol=n0&(z1>z0+.00025);pair[k]={'both_actual_shells_in_expected_source_region':int(n0.sum()),'wrong_actual_depth_order':int(viol.sum())}
  r['pair_order']=pair
 r['combined_broad_spike']=counts(unionSource,unionNative)
 # Keep hook+two targets actual visible lower target field, same source polygons and existing hook evaluation scope.
 q0=json.load(open(D/'crescent/source-boundaries.json'))['boundaries'][str(f)];up=np.array(q0['upper']);low=np.array(q0['lower']);hook=by[own['hook']];shell0=hook.points[:-2].reshape(-1,8,3);t=np.asarray(next(q for q in json.load(open(D/'run/new-hair-meshes-v5b.json'))if q['name']=='Cheek curl | viewer-right flared hook')['railStations']);g=shell0[:,2].copy();g[-1]=(shell0[-1,0]+shell0[-1,4])/2;tt=np.linspace(.69,1,81);G=np.stack([np.interp(tt,t,g[:,i])for i in range(3)],axis=-1);proj=cam(G)[:,:2];start=proj[0];v=(proj[4]-proj[0]);v/=np.linalg.norm(v);yy,xx=np.mgrid[:cam.size[0],:cam.size[1]];roi=((xx+.5-start[0])*v[0]+(yy+.5-start[1])*v[1]>=0);pol=np.concatenate([up,low]);mn=pol.min(0)-8;mx=pol.max(0)+8;roi&=(xx+.5>=mn[0])&(xx+.5<=mx[0])&(yy+.5>=mn[1])&(yy+.5<=mx[1]);im=Image.new('1',(cam.size[1],cam.size[0]));ImageDraw.Draw(im).polygon([tuple(x)for x in np.concatenate([up,low[::-1]])],fill=1);s=np.array(im,bool)&roi;v=(h>=0)&(owner==names.index(own['hook']))&roi;r['hook_fixed']=counts(s,v);r['combined_three_terminals']=counts(unionSource|s,unionNative|v);result.append(r)
 print(f,[(k,round(v.get('tip_error_px',-1),2),round(v.get('IoU',-1),3),round(v.get('source_coverage',-1),3),v.get('actual_shell_occluder_px'))for k,v in r['owners'].items()],r['combined_three_terminals']['IoU'],flush=True)
def agg(rows,key):
 rs=[]
 for r in rows:
  c=r['owners'].get(key) if key in ['broad','spike']else r[key];
  if c and 'IoU'in c:rs.append(c)
 h=sum(r['intersection']for r in rs);s=sum(r['source_pixels']for r in rs);v=sum(r['native_pixels']for r in rs);return {'frames':len(rs),'source_pixels':s,'native_pixels':v,'intersection':h,'IoU':h/max(s+v-h,1),'coverage':h/max(s,1),'tip_error_max_px':max([c['tip_error_px']for c in rs if 'tip_error_px'in c],default=None)}
res={'native_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'scope':'Source previously observed visible terminal polygons clipped to fixed registered distal heights. Actual opaque mesh owner incl occluders, source not native truth or whole hidden shape. f239 spike missing, no scored mask. Hook exact unchanged geometry, independent expected occluder visibility. Train/held-by-fit only, no fit based upon held results.','views':result,'aggregate':{t:{k:agg([r for r in result if r['role']==t],k)for k in ['broad','spike','hook_fixed','combined_broad_spike','combined_three_terminals']}for t in ['train','held']if any(r['role']==t for r in result)}};(D/a.out).write_text(json.dumps(res,indent=2));print(json.dumps(res['aggregate'],indent=2),flush=True)
