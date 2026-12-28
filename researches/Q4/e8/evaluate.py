"""Held/control evaluation only. No correction or fit from true labels/ID."""
from native_glb import *
from render_actual import Renderer,CFG
from fit_expression import height,far
import argparse,sys,time,resource
from itertools import combinations
from scipy.spatial import cKDTree
class Pack:
 def __init__(self,P,F):
  self.f=F;self.t=P[F];self.lo=self.t.min(1);self.hi=self.t.max(1);self.min=self.lo.min(0);self.max=self.hi.max(0);self.c=self.t.mean(1);self.r=np.linalg.norm(self.t-self.c[:,None],axis=2).max(1)
def strict_pair(a,b,g,selfpair=False):
 lo=np.maximum(a.min,b.min);hi=np.minimum(a.max,b.max)
 if (lo>hi).any():return np.empty((0,2),int)
 ia=np.flatnonzero(((a.hi>=lo)&(a.lo<=hi)).all(1));ib=np.flatnonzero(((b.hi>=lo)&(b.lo<=hi)).all(1))
 if not len(ia)or not len(ib):return np.empty((0,2),int)
 flip=False
 if not selfpair and len(ia)>len(ib):a,b=b,a;ia,ib=ib,ia;flip=True
 tree=cKDTree(b.c[ib]);rmax=b.r[ib].max();out=[]
 for A in np.array_split(ia,max(1,(len(ia)+383)//384)):
  q=tree.query_ball_point(a.c[A],a.r[A]+rmax+1e-12);cnt=np.array([len(x)for x in q])
  if cnt.sum()==0:continue
  i=np.repeat(A,cnt);j=ib[np.concatenate([np.asarray(x,int)for x in q])]
  z=((a.hi[i]>=b.lo[j])&(a.lo[i]<=b.hi[j])).all(1)&(np.linalg.norm(a.c[i]-b.c[j],axis=1)<=a.r[i]+b.r[j]+1e-12)
  if selfpair:z&=(i<j)&~(a.f[i,:,None]==b.f[j,None,:]).any((1,2))
  i,j=i[z],j[z]
  if not len(i):continue
  yes=g.penetrating(a.t[i],b.t[j])|g.penetrating(b.t[j],a.t[i]);out.append(np.c_[i[yes],j[yes]])
 if not out:return np.empty((0,2),int)
 v=np.concatenate(out);return v[:,::-1]if flip else v
def score_motion(rows,arm,cam):
 t=CFG['thresholds'];held=[r for r in rows if r['kind'].startswith('held')];allvis=0;named=[];neutral=[];wrong=[];peak=[];onset=[]
 for r in held:
  for side in ['L','R']:
   if far(side,r['yaw'],cam):continue
   allvis+=1;q=r['controls'][arm][side];gt=r['true'][side]
   if q is not None:
    named.append(abs(q-gt))
    if r['event']=='neutral'or (r['true']['L']==0 and r['true']['R']==0):neutral.append(q>t['false_positive'])
    if r['event']in ['L','R']and side!=r['event']and r['true'][r['event']]>0:wrong.append(q>=t['blink_event'])
 # Report timing on actual held known event samples; missing peak is explicit.
 for seq in sorted(set(r['sequence']for r in held)):
  rr=[r for r in held if r['sequence']==seq]
  if rr[0]['event']=='neutral':continue
  for side in ['L','R']:
   if rr[0]['event']not in [side,'B']:continue
   p=[r['controls'][arm][side]for r in rr];a=np.array([np.nan if v is None else v for v in p])
   ok=np.isfinite(a)&(a>=t['blink_event'])
   if not ok.any():peak.append(None);onset.append(None)
   else:peak.append(abs(int(np.nanargmax(a))-3));onset.append(abs(int(np.flatnonzero(ok)[0])-2))
 denN=sum(1 for r in held for s in ['L','R']if not far(s,r['yaw'],cam)and (r['event']=='neutral'or (r['true']['L']==r['true']['R']==0)))
 denW=sum(1 for r in held for s in ['L','R']if not far(s,r['yaw'],cam)and r['event']in ['L','R']and s!=r['event']and r['true'][r['event']]>0)
 return {'held_observable_slots':allvis,'answered':len(named),'unknown':allvis-len(named),'coverage':len(named)/allvis,'mae_conditional':float(np.mean(named))if named else None,'mae_unknown_as_unit_error':float((sum(named)+allvis-len(named))/allvis),'neutral_fp':int(sum(neutral)),'neutral_answered':len(neutral),'neutral_eligible':denN,'neutral_fpr_answered':float(np.mean(neutral))if neutral else None,'wrong_side_fp':int(sum(wrong)),'wrong_side_answered':len(wrong),'wrong_side_eligible':denW,'wrong_side_rate_answered':float(np.mean(wrong))if wrong else None,'held_event_peaks':peak,'held_event_onsets':onset,'held_peak_missed':peak.count(None)}
def main():
 ap=argparse.ArgumentParser()
 for n in ['asset','observations','truth','predictions','calibration','motion','readback','strict-gate','out']:ap.add_argument('--'+n,type=Path,required=True)
 a=ap.parse_args();assert SHA(a.asset)==CFG['source_sha256']and SHA(a.strict_gate)==CFG['strict_gate_sha256']
 sys.path.insert(0,str(a.strict_gate.parent));import strict_crossing_gate as gate
 a.out.mkdir(exist_ok=False);pics=a.out/'actual-rendered';pics.mkdir();t0=time.monotonic()
 g=GLB(a.asset);R=Renderer(g,CFG);p=json.loads((a.predictions/'freeze.json').read_text());truth=json.loads((a.truth/'receipt.json').read_text());O=json.loads((a.observations/'receipt.json').read_text());C=json.loads(a.calibration.read_text());M=json.loads((a.motion/'freeze.json').read_text());B=json.loads((a.readback/'receipt.json').read_text())
 assert p['observations_sha256']==truth['observation_receipt_sha256']==SHA(a.observations/'receipt.json')
 assert p['calibration_freeze_sha256']==SHA(a.calibration);assert M['predictions_freeze_sha256']==SHA(a.predictions/'freeze.json')and M['derived_glb_sha256']==B['asset_sha256']==SHA(a.motion/'all-actual-motion.glb')
 derived=GLB(a.motion/'all-actual-motion.glb');assert derived.bin[:len(g.bin)]==g.bin
 for k in ['nodes','meshes','skins','materials','textures','images','scenes']:assert derived.d.get(k)==g.d.get(k),k
 assert derived.d['animations'][:len(g.d['animations'])]==g.d['animations']
 srcT={r['id']:r for r in truth['rows']};read={ (s['name'],r['id']):r for s in B['frames']for r in s['rows']};parts={m['id']:m for m in B['mesh_contract']};n=0
 for i,z in parts.items():
  assert z['offset']==n and z['V']==len(g.parts[i]['POSITION']);n+=z['V'];ii=g.acc(g.d['meshes'][g.nodes[i]['mesh']]['primitives'][0]['indices']);assert hashlib.sha256(ii.tobytes()).hexdigest()==z['index_sha256'],i
 subjects=[i for i in parts if g.parts[i]['target_names']==['Blink_1_3','Blink_2_3','Blink']];assert len(subjects)==14
 pairlist=[]
 for ids in [list(range(59,71)),list(range(72,84))]:
  sel=[i for i in ids if i in subjects]
  pairlist.extend((i,i)for i in sel);pairlist.extend((i,j)for i,j in combinations(ids,2)if i in sel or j in sel);pairlist.extend((i,196)for i in sel)
 rows=[];mx=0;raw_counts={a:0 for a in ['T','A','B','C']};critical={a:0 for a in ['A','B','C']};apStats={a:[]for a in ['A','B','C']}
 for nrow,row in enumerate(p['rows']):
  q=srcT[row['id']];assert row['image_sha256']==q['source_rgb_sha256'];tfile=a.truth/q['id_file'];assert SHA(tfile)==q['id_sha256'];tid=np.load(tfile)['id'];r={**row,'true':{s:q[s]for s in ['L','R']},'event':q['event'],'kind':q['kind'],'physical':{},'actual_aperture':{}}
  contacts={}
  for arm in ['T','A','B','C']:
   value=r['true']if arm=='T'else row['export_controls'][arm];name='Q4e8_'+arm+'_'+row['sequence'];rr=read[name,row['id']];file=a.readback/rr['file'];assert SHA(file)==rr['sha256'];P=np.fromfile(file,'<f8').reshape(-1,3);assert len(P)==n and np.isfinite(P).all()
   raw=g.pose(value['L'],value['R'],row['yaw'],set(parts));pack={}
   for i,z in parts.items():
    X=P[z['offset']:z['offset']+z['V']];delta=float(np.max(np.linalg.norm(X-raw[i]['P'],axis=1)));mx=max(mx,delta);pack[i]=Pack(X,g.parts[i]['I'])
   assert mx<2e-6,mx
   found=set()
   for i,j in pairlist:
    cross=strict_pair(pack[i],pack[j],gate,selfpair=i==j)
    found.update((i,j,int(f),int(h))for f,h in cross)
   contacts[arm]=found;raw_counts[arm]+=len(found)
   r['physical'][arm]={'raw_strict_pairs':len(found)}
   if arm!='T':
    rgb,idd=R.run(value['L'],value['R'],row['yaw']);fname=arm+'-'+row['id']+'.png';Image.fromarray(rgb).save(pics/fname,compress_level=4)
    m={}
    for side,node in CFG['optics'].items():
     x=tid==node+1;y=idd==node+1;union=(x|y).sum();iou=float((x&y).sum()/union)if union else 1.;hh=height(x);hc=height(y);err=abs(hh-hc)
     m[side]={'source_pixels':int(x.sum()),'predicted_pixels':int(y.sum()),'iou':iou,'height_abs_error_px':err}
     if q['kind'].startswith('held') and not far(side,row['yaw'],O['camera']) and row['controls'][arm][side]is not None:apStats[arm].append([iou,err])
    r['actual_aperture'][arm]={'image':fname,'image_sha256':SHA(pics/fname),'eyes':m}
  for arm in ['A','B','C']:
   new=contacts[arm]-contacts['T'];critical[arm]+=len(new);r['physical'][arm]['new_exact_pairs_vs_source_state']=len(new);r['physical'][arm]['new_cross_part_examples']=[list(x)for x in sorted(new)[:10]]
  rows.append(r)
  if nrow%5==0:print('actual held audit',nrow,'/' ,len(p['rows']),{a:r['physical'][a]['raw_strict_pairs']for a in ['T','A','B','C']},'s',round(time.monotonic()-t0,1),flush=True)
 metrics={};checks={};t=CFG['thresholds']
 for arm in ['A','B','C']:
  z=score_motion(rows,arm,O['camera']);ap=np.array(apStats[arm]);z['actual_aperture_mean_iou']=float(ap[:,0].mean())if len(ap)else None;z['actual_aperture_mean_height_error_px']=float(ap[:,1].mean())if len(ap)else None;z['raw_physical_strict_occurrences']=raw_counts[arm];z['new_strict_occurrences_vs_source_state']=critical[arm];metrics[arm]=z
  checks[arm]={'coverage':z['coverage']>=t['min_observable_coverage'],'held_mae':z['mae_conditional']is not None and z['mae_conditional']<=t['max_held_control_mae'],'neutral_fp':z['neutral_fpr_answered']is not None and z['neutral_fpr_answered']<=t['max_neutral_fpr'],'wrong_side':z['wrong_side_rate_answered']is not None and z['wrong_side_rate_answered']<=t['max_wrong_side_rate'],'peak_timing':bool(z['held_event_peaks'])and all(q is not None and q<=t['max_peak_frame_error'] for q in z['held_event_peaks']),'no_new_physical':critical[arm]==0}
  # boolean coverage always separate; unknowns never counted true negatives.
 b=metrics['A']['neutral_fpr_answered'];c=metrics['B']['neutral_fpr_answered'];delta=None if not b or c is None else (b-c)/b
 checks['B']['neutral_vs_raw_relative_benefit']=delta is not None and delta>=t['min_relative_neutral_fpr_improvement']
 result={'source_sha256':SHA(a.asset),'prediction_freeze_sha256':SHA(a.predictions/'freeze.json'),'native_motion_sha256':M['derived_glb_sha256'],'ordinary_readback_sha256':SHA(a.readback/'receipt.json'),'original_geometry_and_29_clips_exact':True,'actual_reimport_max_delta_m':mx,'actual_native_morph_weight_max_difference':B['actual_ordinary_morph_weight_max_difference'],'actual_checked_pair_roster_per_state':len(pairlist),'actual_source_control_physical_pairs_sum':raw_counts['T'],'all_input_images':len(rows),'held_common_far_eye_unknown_slots':sum(far(s,r['yaw'],O['camera'])for r in rows if r['kind'].startswith('held') for s in ['L','R']),'metrics':metrics,'gates':checks,'relative_neutral_fpr_reduction_B':delta,'verdict':{k:'pass'if all(v.values())else'reject'for k,v in checks.items()},'rows':rows,'seconds':time.monotonic()-t0,'peak_rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'scope':'Actual native rig-planted controls, cached official GLR and mapper, custom fixed-known-pose expression fit. No external video or uncontrolled pose.'}
 (a.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item())+'\n');print(json.dumps({k:result[k]for k in ['metrics','gates','verdict','seconds']},indent=2),flush=True)
if __name__=='__main__':main()
