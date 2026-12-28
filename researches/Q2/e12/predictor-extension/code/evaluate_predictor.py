"""One post-freeze evaluator. Exact original actual source truth, common 7-arm support."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent;P=json.loads((ROOT/'protocol.json').read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--original',required=True,type=Path);ap.add_argument('--e9',required=True,type=Path);ap.add_argument('--inference',required=True,type=Path);ap.add_argument('--frozen',required=True,type=Path);ap.add_argument('--source',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
 a=ap.parse_args();out=a.output;out.mkdir(exist_ok=False)
 t=time.perf_counter();frp=a.frozen/'freeze.json';F=json.loads(frp.read_text());assert F['protocol_sha256']==sha(ROOT/'protocol.json') and F['fit_source_sha256']==sha(ROOT/'fit_predictor.py')
 for x,v in F['files'].items():assert sha(a.frozen/x)==v
 oldp=a.original/'candidate/freeze.json';assert sha(oldp)==P['parent_freeze']==F['parent_freeze_sha256'];old=json.loads(oldp.read_text())
 irp=a.inference/'receipt.json';assert sha(irp)==F['inference_sha256'];ir=json.loads(irp.read_text())
 assert sha(a.e9/'prepare.py')==P['e9_source_preparer'] and sha(a.e9/'evaluate.py')==P['e9_evaluator']
 sys.path.insert(0,str(a.e9));import prepare as prep;import evaluate as ev
 assert sha(a.source)==P['known_source_eval_only'];q=np.load(a.source)
 arms=old['arms']+['P-predictor-depth','J-predictor-normal'];world={k:[] for k in arms};observed=[];held=[];images={}
 def render_truth(cam):return prep.raster(q['P'],q['I'],q['N'],q['triangle_part'],q['target'],cam)
 def comp(cam,t,ds,common,group):
  mask,lab,gn,an,z,ids=t
  row=dict(camera=cam,sourcePixels=int(mask.sum()),commonPixels=int(common.sum()),arms={})
  picture={'source':ev.matte(an,mask)}
  for arm,(d,n) in ds.items():
   v=ev.errors(d,z,common);v.update(ev.coverage(d,z));v['steps']=ev.steps(d,z,common,lab)
   v['normalAngleMAE']=float(np.mean(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[common],gn[common]),-1,1))))) if common.any() else None
   row['arms'][arm]=v;picture[arm]=ev.matte(n,np.isfinite(d))
  images[group]=picture;return row
 for k,row in enumerate(F['rows']):
  cam=row['camera'];truth=render_truth(cam);mask=truth[0];z=truth[4];common=mask.copy();ds={}
  for arm in arms:
   rec=row['arms'][arm] if arm in row['arms'] else old['rows'][k]['arms'][arm];path=(a.frozen if arm in row['arms'] else a.original/'candidate')/rec['file'];assert sha(path)==rec['sha256'];d=np.load(path)['depth_m']
   assert np.array_equal(np.isfinite(d),np.isfinite(ds[arms[0]][0])) if ds else True
   n=ev.normal_from_depth(d,cam['scale']);ds[arm]=d,n;world[arm].append(ev.points(d,cam));common &= np.isfinite(d)
  rr=comp(cam,truth,ds,common,f'obs{k}');dp=a.inference/ir['rows'][k]['path'];assert sha(dp)==ir['rows'][k]['sha256'];pred=np.load(dp)['depth']
  gp=a.original/'candidate'/f'registered-depth-{k:02d}.npz';assert sha(gp)==old['files'][f'candidate/{gp.name}'];gen=np.load(gp)['gray']
  rr['orderAndOracleGauge']={}
  for name,raw in [('ImageGen',gen),('DepthAnythingV2',pred)]:
   g=raw[common].astype(float);y=z[common].astype(float);lo,hi=np.quantile(g,[.1,.9]);xx=(g-lo)/(hi-lo);ac,bc=np.linalg.lstsq(np.c_[xx,np.ones(len(xx))],y,rcond=None)[0];pos=max(float(ac),0.);b=float(np.mean(y-pos*xx))
   rr['orderAndOracleGauge'][name]=dict(rawPositiveSpearman=float(spearmanr(g,y).statistic),unconstrainedScaleMm=float(ac*1000),evaluatorOnlyPositiveAffineMAEMm=float(np.mean(np.abs(pos*xx+b-y))*1000),rangeP10P90=[float(lo),float(hi)])
   im=np.full(mask.shape,0.,float);im[common]=.08+.92*np.clip((raw[common]-lo)/(hi-lo),0,1);images[f'obs{k}'][name]=Image.fromarray(np.uint8(im*255)).convert('RGB')
  observed.append(rr)
 world={k:(np.concatenate([x[0] for x in v]),np.concatenate([x[1] for x in v])) for k,v in world.items()}
 for k,(yaw,el) in enumerate([(11.25,0),(33.75,0),(20,15),(40,-15),(-25,0),(70,0),(95,0),(-60,0),(135,10)]):
  cam=prep.camera(yaw,el,320,float(q['scale'])*320/640);truth=render_truth(cam);common=truth[0].copy()
  ds={arm:ev.splat(Pt,N,cam) for arm,(Pt,N) in world.items()}
  for d,n in ds.values():common &= np.isfinite(d)
  held.append(comp(cam,truth,ds,common,f'held{k}'))
 def summary(rows):
  result={}
  for arm in arms:
   v=[r['arms'][arm] for r in rows]
   def m(k):
    x=[z[k] for z in v if z[k] is not None];return float(np.mean(x)) if x else None
   result[arm]=dict(MAE=m('mae_mm'),coverage=m('true_coverage'),overdraw=m('overdraw'),nonempty=sum(x['mae_mm'] is not None for x in v))
  return result
 O=summary(observed);H=summary(held[:4]);X=summary(held[4:]);A0,A1,N,D,C,Pd,J=arms
 vp=dict(observed_ge20=O[Pd]['MAE']<=.8*O[D]['MAE'],held_ge20=H[Pd]['MAE']<=.8*H[D]['MAE'],positive_order=all(v['orderAndOracleGauge']['DepthAnythingV2']['rawPositiveSpearman']>0 for v in observed),coverage=H[Pd]['coverage']>=H[D]['coverage']-.03,overdraw=H[Pd]['overdraw']<=H[D]['overdraw']+.03,all_held=H[Pd]['nonempty']==4)
 vj=dict(observed_ge10=O[J]['MAE']<=.9*O[N]['MAE'],held_ge10=H[J]['MAE']<=.9*H[N]['MAE'],coverage=H[J]['coverage']>=H[N]['coverage']-.03,overdraw=H[J]['overdraw']<=H[N]['overdraw']+.03,all_held=H[J]['nonempty']==4)
 result=dict(scope='One same source, retrospective same nine held, exact oracle mask and cameras; visible point representation only',parent_freeze_sha256=sha(oldp),freeze_sha256=sha(frp),source_sha256=sha(a.source),observed=observed,held=held,observedSummary=O,nearHeldSummary=H,outOfSpanSummary=X,predictorVsImageGenGates=vp,predictorVsImageGenPassed=all(vp.values()),jointVsNormalGates=vj,jointVsNormalPassed=all(vj.values()),evalSeconds=time.perf_counter()-t,inferenceReceiptSha=sha(irp))
 (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 # One actual source and both inferred depths + reconstructions.
 cols=['source',N,D,C,Pd,J];heads=['Actual source','N normals','D ImageGen depth','C joint ImageGen','P DA-V2 depth','J joint DA-V2'];sz=182;left=183;W=left+sz*len(cols);Hh=116+sz*6+95
 b=Image.new('RGB',(W,Hh),(23,28,38));draw=ImageDraw.Draw(b)
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',21)
 draw.text((12,10),'Q2/e12 | Same actual head, ImageGen vs purpose-built CPU depth',font=bold,fill='white')
 draw.text((12,40),'Two calibrated input RGB views; relative inverse depth; identical silhouette-only gauge; generated normal cue fixed.',font=font,fill='#D9E0EB')
 draw.text((12,63),'Retrospective same held views; actual visible points, not a closed head.',font=font,fill='#D9E0EB')
 for j,name in enumerate(heads):draw.text((left+j*sz+3,94),name,font=font,fill='white')
 for k,(key,title) in enumerate([('obs0','Observed front'),('obs1','Observed +45°'),('held0','Held +11.25°'),('held1','Held +33.75°'),('held2','Held +20°/+15°'),('held4','Held −25°')]):
  yy=116+k*sz;draw.text((8,yy+5),title,font=font,fill='white')
  for j,c in enumerate(cols):b.paste(images[key][c].resize((sz-4,sz-4),Image.Resampling.LANCZOS),(left+j*sz,yy))
  if key.startswith('obs'):
   for j,c in enumerate(['ImageGen','DepthAnythingV2']):
    b.paste(images[key][c].resize((79,79),Image.Resampling.LANCZOS),(8+j*85,yy+30))
   draw.text((8,yy+116),'ImageGen   DA-V2',font=font,fill='white')
 yy=116+6*sz+8
 draw.text((8,yy),'Observed / held common MAE (mm): '+ ' | '.join(f'{a.split("-")[0]} {O[a]["MAE"]:.2f} / {H[a]["MAE"]:.2f}' for a in cols[1:]),font=font,fill='white')
 draw.text((8,yy+27),f'Purpose-built vs ImageGen: {sum(vp.values())}/{len(vp)}. Combined vs normals: {sum(vj.values())}/{len(vj)}. No hidden-depth fitting.',font=font,fill='white')
 b.save(out/'actual-depth-predictor-comparison.jpg',quality=91)
 print(json.dumps(dict(O=O,H=H,predictor_vs_imagegen=vp,joint_vs_normal=vj,ranks=[r['orderAndOracleGauge'] for r in observed]),indent=2,allow_nan=False),flush=True)
if __name__=='__main__':main()
