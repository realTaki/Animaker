"""Frozen final evaluator. Direct native GLB readback and actual local posed source metrics."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);O=Path(sys.argv[2]);E14=Path(sys.argv[3]);sys.path.insert(0,str(O));sys.path.insert(0,str(E14));sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact
from reduce import topo
def module(name,p):
 q=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(q);q.loader.exec_module(m);return m
old=module('old',O/'evaluate-validation.py');surf=module('surf',E14/'evaluate-recover.py')
old.D=D;old.states=['rest'];ren=surf.ren;ren.S=512;ren.span=.24;ren.center=np.zeros(3)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 start=time.monotonic();E=D/'evaluation';E.mkdir();f=E/'frames';f.mkdir()
 cfg=json.load(open(D/'preflight.json'));m=np.load(D/'masks-private.npz');assert sha(D/'masks-private.npz')==cfg['mask_sha'];roi=m['roi'];names=['source','A','B']
 models={n:old.inspect(n)for n in names};gl={n:PosedGLB(D/(n+'.glb'))for n in names};clip='Knee_L_native_diagnostic_110';pr={};source=models['source']
 # Standard imported animation's old clip and new channel values identical across arms.
 def anim(g):
  r={}
  for a in g.doc['animations']:
   r[a['name']]=[(ch['target'],g.array(a['samplers'][ch['sampler']]['input']).tolist(),g.array(a['samplers'][ch['sampler']]['output']).tolist(),a['samplers'][ch['sampler']]['interpolation'])for ch in a['channels']]
  return r
 aa=anim(gl['source']);assert len(aa)==5;assert all(anim(gl[k])==aa for k in 'AB')
 ori=PosedGLB(O/'PC-original-copy.glb');assert {k:v for k,v in aa.items()if k!=clip}==anim(ori)
 for n in names:
  z=models[n];ids=z['lineage']['physical_source_face'];z['face_ids']=ids;z['keep']=roi[ids]
  assert len(ids)==len(z['F']) and len(np.unique(ids))==len(ids)
  g=gl[n];p=g.doc['meshes'][0]['primitives'][0];raw=g.array(p['attributes']['_SOURCE_VERTEX_ID']).ravel().astype(int);sids,first,rv=np.unique(raw,return_index=True,return_inverse=True);assert np.array_equal(sids,z['ids'])
  z['pose']={}
  for ang,t in zip([0,30,60,90,110],[0,.3,.6,.9,1.1]):
   p=g.parts()[0].points if ang==0 else g.parts(clip=clip,time=float(np.float32(t)))[0].points
   assert np.isfinite(p).all()and np.max(np.abs(p-p[first][rv]))<1e-10
   z['pose'][str(ang)]=p[first]
  pr[n]=z['readback']
 # True native old clip source geometry and actual new all retained posed rows exact.
 exactposes={};protected={};srcface=source['lineage']['physical_source_F']
 for n in 'AB':
  z=models[n];ix=np.searchsorted(source['ids'],z['ids']);assert np.array_equal(source['ids'][ix],z['ids'])
  exactposes[n]={s:float(np.max(abs(source['pose'][s][ix]-p)))for s,p in z['pose'].items()};assert all(x==0 for x in exactposes[n].values())
  ids=z['face_ids'];sel=np.flatnonzero(m[n+'_protect']);k=np.searchsorted(ids,sel);assert np.array_equal(ids[k],sel) and np.array_equal(z['lineage']['physical_source_F'][k],srcface[sel])
  protected[n]=True
 res={'scope':'Actual native full source and native reduced copies; generated diagnostic flex on original native source rig, no mocap. ROI proper crossing domain selected region vs all actual full body topology, exterior-exterior unchanged native P/I proof, no swept claim. Isolated region render excludes full-context occlusion.','native_readback':pr,'all_five_retained_native_poses_exact':exactposes,'original_4_and_new_native_clip_values_exact':True,'outside_and_semantic_protected_source_directed_faces_exact':protected,'states':{},'candidate_freeze_sha':sha(D/'candidate-freeze.sha256')}
 pairs_total={n:[]for n in names};center=m['center'];M=m['frame']
 for si,ang in enumerate(['0','30','60','90','110']):
  st={};physical={};masks={}
  for n in names:
   z=models[n];P=z['pose'][ang];F=z['F'];local=F[z['keep']]
   pair=exact(P,F,z['keep']);pid=np.sort(z['face_ids'][pair],axis=1);pset=set(map(tuple,pid.tolist()))
   physical[n]=np.array(sorted(pset),int).reshape(-1,2);pairs_total[n].append(len(pset))
   st[n]={'global_topology':topo(P,F),'local_triangle_count':len(local),'strict_roi_vs_full_pairs':len(pset),'mean_actual_displacement_mm':float(np.mean(np.linalg.norm(P[z['ids'].searchsorted(z['ids'][np.unique(local)])]-z['pose']['0'][np.unique(local)],axis=1))*1000) if False else float(np.mean(np.linalg.norm(P[np.unique(local)]-z['pose']['0'][np.unique(local)],axis=1))*1000),'views':{}}
   for vi,a in enumerate(cfg['views']):
    ma,cl,wi=ren.render((P-center)@M,local,*a);masks[n,vi]=ma
    for mode,img in [('mask',ma.astype('u1')*255),('clay',cl),('wire',wi)]:Image.fromarray(img).save(f/f'{n}-{ang}-{vi}-{mode}.png')
   if n!='source':
    st[n]['surface']=surf.surface(source['pose'][ang],source['F'][source['keep']],P,local,20261229+si)
    for vi in range(len(cfg['views'])):st[n]['views'][str(vi)]=surf.score(masks['source',vi],masks[n,vi])
    ss=set(map(tuple,physical['source'].tolist()));st[n]['new_source_face_pairs']=len(pset-ss);st[n]['lost_source_face_pairs']=len(ss-pset);physical[n+'_new']=np.array(sorted(pset-ss),int).reshape(-1,2)
  np.savez_compressed(E/f'{ang}-pairs-private.npz',**physical)
  for n in names:np.savez_compressed(E/f'{n}-{ang}-posed-private.npz',P=models[n]['pose'][ang],F=models[n]['F'],face_ids=models[n]['face_ids'])
  res['states'][ang]=st
  print(ang,{n:st[n]['strict_roi_vs_full_pairs']for n in names},{n:st[n]['surface']['source_to_candidate_RMS_mm']for n in 'AB'},flush=True)
 aggregate={}
 for n in 'AB':
  rows=[v[n]for v in res['states'].values()];rest=rows[0];flex=rows[1:];io=[x['IoU']for x in rest['views'].values()]
  g={'same_budget':all(x['global_topology']['T']==16508 and x['local_triangle_count']==464 for x in rows),'global_topology':all(all(x['global_topology'][k]==s['source']['global_topology'][k]for k in ('boundary','nonmanifold','same_dir_shared','degenerate','duplicates','Euler'))for x,s in zip(rows,res['states'].values())),'native_attributes_and_protected_exact':all(x==0 for x in exactposes[n].values()) and protected[n] and pr[n]['source_morph_P_and_N_channels_exact']==98 and pr[n]['all_four_UV_corners_exact'] and pr[n]['all_source_position_and_normal_corner_exact'],'zero_new_source_face_ROI_pairs':all(x['new_source_face_pairs']==0 for x in rows),'rest_RMS':rest['surface']['source_to_candidate_RMS_mm']<=1,'all_flex_RMS':all(x['surface']['source_to_candidate_RMS_mm']<=2 for x in flex),'rest_normal':rest['surface']['mean_normal_deg']<=15,'rest_mean_IoU':float(np.mean(io))>=.97,'rest_each_IoU':min(io)>=.95}
  aggregate[n]={'criteria':g,'pass_count':sum(g.values()),'absolute_all_pass':all(g.values()),'rest_RMS_mm':rest['surface']['source_to_candidate_RMS_mm'],'rest_mean_IoU':float(np.mean(io)),'rest_min_IoU':float(min(io)),'rest_mean_normal_deg':rest['surface']['mean_normal_deg'],'mean_flex_RMS_mm':float(np.mean([x['surface']['source_to_candidate_RMS_mm']for x in flex])),'mean_flex_contour_px':float(np.mean([v['symmetric_contour_px']for x in flex for v in x['views'].values()])),'new_pair_occurrences':sum(x['new_source_face_pairs']for x in rows),'lost_pair_occurrences':sum(x['lost_source_face_pairs']for x in rows)}
 a,b=[aggregate[n]for n in 'AB'];comparison={'B_RMS_gain':1-b['mean_flex_RMS_mm']/a['mean_flex_RMS_mm'],'criteria':{'at_least_10pct_flex_RMS_gain':b['mean_flex_RMS_mm']<=.9*a['mean_flex_RMS_mm'],'no_flex_contour_regression':b['mean_flex_contour_px']<=a['mean_flex_contour_px'],'rest_RMS_not_worse_A_plus_0_25mm':b['rest_RMS_mm']<=a['rest_RMS_mm']+.25,'B_absolute_all_pass':b['absolute_all_pass']}}
 comparison['numeric_pass']=all(comparison['criteria'].values());res['aggregate']=aggregate;res['comparison']=comparison;res['source_A_B_local_pair_counts']=pairs_total;res['seconds']=time.monotonic()-start;save(E/'result.json',res);print(aggregate,comparison,flush=True)
if __name__=='__main__':main()
