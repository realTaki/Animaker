"""Exact original A/B held scorer reused; read exact existing source captures, score new D only after freeze."""
import sys,json,time,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);AB=Path(sys.argv[2]);sys.path.insert(0,str(AB))
spec=importlib.util.spec_from_file_location('earlier',AB/'evaluate-recover.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 start=time.monotonic();E=D/'evaluation';E.mkdir();rig=dict(np.load(AB/'observation/rig-only.npz'));names=rig['joints'].tolist();rr=json.load(open(AB/'eval-private/truth-export.json'));cr=json.load(open(D/'export-receipt.json'));m.D=AB;truth=m.read('truth',rr,rig);m.D=D;z=m.read('D',cr,rig);ci=z['cuff'];cs=truth['cuff'];nr={**z['native'],'cuff_raw_P_max_m':float(np.max(np.abs(z['Praw'][ci]-truth['Praw'][cs]))),'cuff_W_max':float(np.max(np.abs(z['W'][ci]-truth['W'][cs]))),'actual_cuff_posed_max_m':{s:float(np.max(np.linalg.norm(z['P'][s][ci]-truth['P'][s][cs],axis=1)))for s in m.states}};res={'scope':'Existing exact shared reused parametric native body field D coordinate-composed. Same original actual observation input, final physical budget, known rig/cuff and native pose, exact historic held source raster and frozen source states. No source fit truth or held tuning, no prior candidate edited.','candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'native':nr,'states':{}}
 for si,s in enumerate(m.states):
  P=z['P'][s];F=z['F'];src=np.load(AB/'evaluation'/f'truth-{s.replace("@","_")}-physical.npz');assert np.array_equal(src['P'],truth['P'][s])and np.array_equal(src['F'],truth['F'])
  pa=m.exact(P,F,np.ones(len(F),bool));cat=m.category(z['W'],F,names,pa);sc=m.category(truth['W'],truth['F'],names,src['pairs']);v={'topology':m.top(P,F),'strict_pairs':len(pa),'source_strict_pairs':len(src['pairs']),'categories':cat,'new_family':sorted(set(cat)-set(sc)),'surface':m.surface(truth['P'][s],truth['F'],P,F,20261229+si),'views':{}}
  np.savez_compressed(E/f'D-{s.replace("@","_")}-physical.npz',P=P,F=F,pairs=np.asarray(pa,int).reshape(-1,2))
  for i,(theta,tilt)in enumerate(m.ren.held):
   a,cl,wi=m.ren.render(P,F,theta,tilt);sm=np.asarray(Image.open(AB/'evaluation'/f'truth-{s.replace("@","_")}-{i}-mask.png'))>0;v['views'][str(i)]={**m.score(sm,a),'source_clipped_image_border':bool(sm[[0,-1],:].any()or sm[:,[0,-1]].any()),'candidate_clipped_image_border':bool(a[[0,-1],:].any()or a[:,[0,-1]].any())}
   for mode,im in [('mask',a.astype('u1')*255),('clay',cl),('wire',wi)]:Image.fromarray(im).save(E/f'D-{s.replace("@","_")}-{i}-{mode}.png')
  res['states'][s]=v;print(s,len(pa),v['surface'],flush=True)
 rows=list(res['states'].values());rest=rows[0];io=[x['IoU']for x in rest['views'].values()];g={'same_final_budget':nr['T']==464,'rest_IoU_mean':float(np.mean(io))>=.92,'all_rest_IoU':min(io)>=.88,'rest_RMS':rest['surface']['source_to_candidate_RMS_mm']<=2,'all_flex_RMS':all(r['surface']['source_to_candidate_RMS_mm']<=3 for r in rows[1:]),'rest_normal_mean':rest['surface']['mean_normal_deg']<=15,'physical_safe':all((x['strict_pairs']==0 if x['source_strict_pairs']==0 else not x['new_family'])and x['topology']['boundary']==48 and not any(x['topology'][k]for k in ('nonmanifold','bad_winding','degenerate'))for x in rows),'cuff_exact':nr['cuff_raw_P_max_m']==0 and nr['cuff_W_max']<2e-7 and max(nr['actual_cuff_posed_max_m'].values())<1e-7};res['gates']={'criteria':g,'pass_count':sum(g.values()),'total':len(g),'numeric_pass':all(g.values()),'rest_mean_IoU':float(np.mean(io)),'rest_min_IoU':float(min(io)),'all_state_mean_RMS_mm':float(np.mean([x['surface']['source_to_candidate_RMS_mm']for x in rows])),'mean_held_contour_px':float(np.mean([v['symmetric_contour_px']for x in rows for v in x['views'].values()]))};res['previous_A_B']=json.load(open(AB/'evaluation/result.json'))['gates'];res['seconds']=time.monotonic()-start;save(E/'result.json',res);print(res['gates'],flush=True)
if __name__=='__main__':main()
