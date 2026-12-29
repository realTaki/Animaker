"""Frozen held evaluator actual native pose/source, no fitting."""
import sys,json,hashlib,time,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import render
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);E14=Path(sys.argv[2]);sys.path.insert(0,str(R/'base/qa'));sys.path.insert(0,str(E14))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
s=importlib.util.spec_from_file_location('ds',E14/'evaluate-recover.py');ds=importlib.util.module_from_spec(s);s.loader.exec_module(ds)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
states=[('rest',None,0),('bend_half','TorsoBend_X',.5),('bend_full','TorsoBend_X',1),('side_half','TorsoSide_Z',.5),('side_full','TorsoSide_Z',1)]
def native(n,a,rig,e):
 g=PosedGLB(D/(n+'.glb'));p=g.doc['meshes'][0]['primitives'][0];q=g.array(p['attributes']['POSITION']);f=g.array(p['indices']).reshape(-1,3).astype(int);assert np.array_equal(q,(a['P']+rig['origin']).astype('f4')) and np.array_equal(f,a['F'])
 A=p['attributes'];assert np.isfinite(g.array(A['NORMAL'])).all()and np.isfinite(g.array(A['TEXCOORD_0'])).all();J=g.array(A['JOINTS_0']).astype(int);w=g.array(A['WEIGHTS_0']);W=np.zeros((len(q),60))
 for i in range(4):np.add.at(W,(np.arange(len(q)),J[:,i]),w[:,i])
 assert np.array_equal(g.array(g.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(rig['bind']).astype('f4'))
 P={};clips={}
 for nm,clip,t in states:
  x=g.parts()[0]if clip is None else g.parts(clip=clip,time=t)[0];assert np.array_equal(x.triangles,f)and np.isfinite(x.points).all();P[nm]=x.points-rig['origin']
 for a0 in g.doc['animations']:
  clips[a0['name']]=[[ch['target'],g.array(a0['samplers'][ch['sampler']]['input']).tolist(),g.array(a0['samplers'][ch['sampler']]['output']).tolist()]for ch in a0['channels']]
 cu=np.asarray(e['cuff'],int)[np.argsort(np.asarray(e['obs_cuff_ids'],int))]
 return {'P':P,'F':f,'raw':q,'W':W,'cuff':cu,'clips':clips,'native':{'T':len(f),'V':len(q),'source_bind_exact':True,'native_P_I_exact':True,'normal_uv_finite':True,'native_weight_error':float(abs(W.sum(1)-1).max()),'native_clips':list(clips)}}
def main():
 start=time.monotonic();cfg=json.load(open(D/'observation/packet.json'));rig=dict(np.load(D/'observation/rig-only.npz'));t=np.load(D/'eval-private/source.npz');tr=json.load(open(D/'eval-private/truth-export.json'));er=json.load(open(D/'export-receipt.json'));source=native('truth',t,rig,tr['truth']);ctx=native('context',{'P':t['context_P'],'F':t['context_F']},rig,tr['context']);models={'source':source,'A':native('A',np.load(D/'A-geometry.npz'),rig,er['A']),'B':native('B',np.load(D/'B-geometry.npz'),rig,er['B'])}
 assert all(z['clips']==source['clips']for z in [ctx,models['A'],models['B']])
 E=D/'evaluation';E.mkdir();res={'scope':'Actual source native isolated continuous torso; common exact declared cuff P/W and native bind. Six true masks only to fitter. Posed comparison known true native source skin versus same generic rig/cuff weights candidate. Actual native diagnostic source joint clips not capture. No full branching torso or topology transplant.','candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'native':{},'states':{}}
 tree=cKDTree(source['P']['rest'])
 for k,z in models.items():
  cu=z['cuff'];sc=source['cuff'];r0={**z['native'],'actual_cuff_P_max_m':float(abs(z['raw'][cu]-source['raw'][sc]).max()),'actual_cuff_W_max':float(abs(z['W'][cu]-source['W'][sc]).max()),'cuff_pose_max_m':{s:float(abs(z['P'][s][cu]-source['P'][s][sc]).max())for s,_,_ in states}}
  if k!='source':
   # Actual posthoc nearest source-vertex native weights/displacements, approximate correspondence; not used in fit.
   mid=np.setdiff1d(np.arange(len(z['raw'])),cu);dist,ix=tree.query(z['P']['rest'][mid]);r0['source_skin_diagnostic']={'approximate_nearest_rest_source_vertex_mean_distance_mm':float(dist.mean()*1000),'mean_native_weight_L1':float(abs(z['W'][mid]-source['W'][ix]).sum(1).mean()),'native_displacement_RMS_mm':{s:float(np.sqrt(np.mean(np.sum(((z['P'][s][mid]-z['P']['rest'][mid])-(source['P'][s][ix]-source['P']['rest'][ix]))**2,axis=1)))*1000)for s,_,_ in states}}
  res['native'][k]=r0
 for si,(nm,_,_) in enumerate(states):
  rr={};masks={}
  for k,z in models.items():
   P,F=z['P'][nm],z['F'];pa=exact(P,F,np.ones(len(F),bool));pc=cross_exact(P,F,ctx['P'][nm],ctx['F']);tt=ds.top(P,F)
   v={'topology':tt,'self_pairs':len(pa),'context_pairs':len(pc),'views':{}}
   for i,a in enumerate(cfg['held_views']):
    ma,cl,wi,_=render.render(P,F,*a,cfg['span_m'],cfg['res']);masks[k,i]=ma
    for mode,im in [('mask',ma.astype('u1')*255),('clay',cl),('wire',wi)]:Image.fromarray(im).save(E/f'{k}-{nm}-{i}-{mode}.png')
    if k!='source':
     v['views'][str(i)]=ds.score(masks['source',i],ma);v['views'][str(i)]['both_unclipped']=not bool(ma[[0,-1],:].any()or ma[:,[0,-1]].any()or masks['source',i][[0,-1],:].any()or masks['source',i][:,[0,-1]].any())
   if k!='source':v['surface']=ds.surface(source['P'][nm],source['F'],P,F,20261229+si)
   np.savez_compressed(E/f'{k}-{nm}-physical.npz',P=P,F=F,self_pairs=pa,context_pairs=pc);rr[k]=v
  res['states'][nm]=rr;print(nm,{k:[v['self_pairs'],v['context_pairs'],v.get('surface',{}).get('source_to_candidate_RMS_mm')]for k,v in rr.items()},flush=True)
 agg={}
 for k in 'AB':
  rows=[q[k]for q in res['states'].values()];t0=rows[0];iv=[v['IoU']for v in t0['views'].values()];n=res['native'][k]
  g={'matched_open_topology_all_states':all(q['topology']['T']==1658 and q['topology']['boundary']==122 and q['topology']['Euler']==0 and not any(q['topology'][a]for a in ['nonmanifold','bad_winding','degenerate'])for q in rows),'rest_RMS':t0['surface']['source_to_candidate_RMS_mm']<=4,'rest_normal':t0['surface']['mean_normal_deg']<=20,'rest_mean_IoU':float(np.mean(iv))>=.93,'rest_each_IoU':min(iv)>=.88,'all_flex_RMS':all(q['surface']['source_to_candidate_RMS_mm']<=8 for q in rows[1:]),'cuff_exact':n['actual_cuff_P_max_m']==0 and n['actual_cuff_W_max']<2e-7 and max(n['cuff_pose_max_m'].values())<1e-7,'source_relative_self_context':all(q[k]['self_pairs']<=q['source']['self_pairs'] and q[k]['context_pairs']<=q['source']['context_pairs']for q in res['states'].values())}
  agg[k]={'gates':g,'count':sum(g.values()),'total':len(g),'all_pass':all(g.values()),'mean_rest_IoU':float(np.mean(iv)),'min_rest_IoU':float(min(iv)),'rest_RMS_mm':t0['surface']['source_to_candidate_RMS_mm'],'rest_mean_normal_deg':t0['surface']['mean_normal_deg'],'mean_flex_RMS_mm':float(np.mean([q['surface']['source_to_candidate_RMS_mm']for q in rows[1:]])),'mean_held_contour_px':float(np.mean([v['symmetric_contour_px']for q in rows for v in q['views'].values()])),'mean_rest_contour_px':float(np.mean([v['symmetric_contour_px']for v in t0['views'].values()]))}
 a,b=agg['A'],agg['B'];c={'rest_gain_at_least_10pct':b['rest_RMS_mm']<=.9*a['rest_RMS_mm'],'no_mean_held_contour_regression':b['mean_held_contour_px']<=a['mean_held_contour_px'],'no_mean_flex_RMS_regression_over_1mm':b['mean_flex_RMS_mm']<=a['mean_flex_RMS_mm']+1,'B_absolute_all_pass':b['all_pass']}
 res['aggregate']=agg;res['B_comparison']={'criteria':c,'count':sum(c.values()),'total':len(c),'all_pass':all(c.values()),'relative_rest_RMS_gain':1-b['rest_RMS_mm']/a['rest_RMS_mm']};res['seconds']=time.monotonic()-start;save(E/'result.json',res);print(agg,res['B_comparison'],flush=True)
if __name__=='__main__':main()
