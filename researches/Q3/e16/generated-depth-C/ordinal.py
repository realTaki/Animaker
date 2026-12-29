from pathlib import Path
import sys,json,hashlib,argparse,numpy as np
H=Path(__file__).resolve().parent;import qualify as q
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();cfg=q.cfg;E13=q.E13;K=q.K
s=(E13/'audit.py').read_text();ns={'__file__':str(E13/'audit.py')};exec(compile(s.split('# Actual source-visible charts')[0],str(E13/'audit.py'),'exec'),ns);assert ns['rawsha']==cfg['akane_fbx_sha256'];AP,AT,al=ns['AP'],ns['AT'],ns['al'];from render_views import Camera,raster
native=[];depth=[]
for i,c in enumerate(cfg['train_views']):
 cam=Camera(cfg['target_m'],cfg['span_m'],c['yaw_deg'],c['pitch_deg'],(128,128));hit,_,d=raster(cam(AP),AT,cam.size,one_sided=False);m=hit>=0;lab=np.zeros((128,128),np.uint8);lab[m]=al[2][hit[m]]+1;native.append(lab);depth.append(np.where(m,d,np.nan))
native=np.array(native);depth=np.array(depth);chosen=np.array(cfg['selected_original_source_ids']);target=np.isin(native,chosen);B=np.load(q.E/'train/B-visible-depth.npz',allow_pickle=False);assert np.array_equal(target,np.isfinite(B['depth_camera_m'])) and np.array_equal(depth[target],B['depth_camera_m'][target])
SAME=[(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0),(2,2),(2,-2),(0,3),(3,0)];CROSS=[(0,1),(1,0),(1,1),(1,-1),(0,2),(2,0)]
def slices(dy,dx):return (slice(max(0,-dy),min(128,128-dy)),slice(max(0,-dx),min(128,128-dx))),(slice(max(0,dy),min(128,128+dy)),slice(max(0,dx),min(128,128+dx)))
def pair_stats(C,mode,threshold,view=None,lock=None):
 counts=np.zeros(5,np.int64) # eligible, covered, correct, wrong, tie
 for t in (range(6)if view is None else [view]):
  for dy,dx in (SAME if mode=='same_lock' else CROSS):
   s1,s2=slices(dy,dx);a,b=native[t][s1],native[t][s2];d1,d2=depth[t][s1],depth[t][s2];p1,p2=C[t][s1],C[t][s2];ta,tb=np.isin(a,chosen),np.isin(b,chosen)
   if mode=='same_lock':m=(a==b)&ta; m=m&(a==lock)if lock is not None else m
   elif mode=='cross_selected_targets':m=(a!=b)&ta&tb
   else:m=(a>0)&(b>0)&(a!=b)&(ta^tb)
   diff=(d1-d2)*1000;m&=np.isfinite(diff)&(np.abs(diff)>=threshold);p=(p1-p2)*1000;v=m&np.isfinite(p);tie=v&(np.abs(p)<=1);ok=v&~tie&(np.sign(p)==np.sign(diff));wrong=v&~tie&~ok
   counts+=np.array([m.sum(),v.sum(),ok.sum(),wrong.sum(),tie.sum()])
 e,v,c,w,t=map(int,counts);assert v==c+w+t
 return {'eligible_pairs':e,'covered_pairs':v,'correct_order_sign':c,'wrong_sign':w,'ties_or_small_est_step':t,'coverage':v/e if e else None,'correct_among_covered':c/v if v else None,'correct_among_eligible':c/e if e else None,'descriptive_ordinal_support':bool(e>=50 and v/e>=.8 and c/v>=.75)if e and v else False}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();fg,val,C,sz,raw=q.parse(a.image);modes={'same_lock':[2,5],'cross_selected_targets':[5,10],'cross_target_context':[5,10]};res={'schema':'Q3-e16-C-predeclared-relative-order-diagnostic-v1','image_sha256':sha(a.image),'original_metric_qualification_unchanged':True,'threshold_eligible_pairs_min':50,'threshold_coverage_ge80_correct_covered_ge75':True,'modes':{}};a.out.mkdir(mode=0o700,exist_ok=False)
 for mode,thresholds in modes.items():
  res['modes'][mode]={}
  for th in thresholds:
   r=pair_stats(C,mode,th);r['per_view']=[pair_stats(C,mode,th,view=i)for i in range(6)]
   if mode=='same_lock':r['per_target']={str(g):pair_stats(C,mode,th,lock=g)for g in chosen}
   res['modes'][mode][str(th)]=r
 (a.out/'ordinal-result.json').write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n');summary={mode:{th:{k:v[k]for k in ('eligible_pairs','covered_pairs','correct_among_covered','correct_among_eligible','descriptive_ordinal_support')}for th,v in x.items()}for mode,x in res['modes'].items()};print(json.dumps({'sha':sha(a.out/'ordinal-result.json'),'summary':summary},indent=2))
