"""Post-freeze true actual geometry evaluation. Never imported by fitter."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
P=json.load(open(ROOT/'protocol.json'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mean(a):return float(np.mean(a)) if len(a) else None
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--e9-code',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);a=ap.parse_args()
 sys.path.insert(0,str(a.e9_code));import prepare as prep;import evaluate as ev
 assert sha(a.e9_code/'prepare.py')=='abf0dee6c7aff7fa0469f67d401227646d12131e9caa711fe06ad840ffea5b90'
 assert sha(a.e9_code/'evaluate.py')=='f04e49b04f402b7582e67e4e6301ec0fdd64f348f1078c8fd653029532899817'
 assert sha(a.source)==P['known_source_sha256']
 folder=ROOT/'candidate';fr=json.load(open(folder/'freeze.json'));assert sha(ROOT/'protocol.json')==fr['protocolSHA256'];assert sha(ROOT/'fit_depth.py')==fr['fitSourceSHA256'];assert sha(ROOT/'observations'/'receipt.json')==fr['sourceObservationSHA256']
 for k,v in fr['files'].items():assert sha(ROOT/k)==v
 for x in fr['inputDepths']:assert sha(x['path'])==x['sha256']
 out=ROOT/'evaluation';out.mkdir(exist_ok=False);result=dict(scope='Actual private HJT known source; depth is inferred relative prior; exact fixed oracle camera/mask/labels. No true metric depth or hidden source used in fit. Two-view point projection not closed mesh.',candidateFreezeSHA256=sha(folder/'freeze.json'),sourceSHA256=sha(a.source),eligible=fr['eligible'])
 if not fr['eligible']:
  result['abstained']=True;result['reason']='One or both maps/source common support failed fixed eligibility. No competing selection, no fit beyond eligible stage.';result['inputDiagnostics']=[{k:v for k,v in row.items() if k not in ('arms',)} for row in fr['rows']]
  (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(result['reason']);return
 # Only now load source actual hidden geometry. Re-render actual held source in novel fixed poses once.
 q=np.load(a.source);s=float(q['scale'])*320/640;target=q['target'];ARMS=fr['arms'];world={k:[] for k in ARMS};images={};observed=[];held=[];allSourceCamera=[]
 def truth(cam):
  m,lab,gn,an,z,ids=prep.raster(q['P'],q['I'],q['N'],q['triangle_part'],target,cam);return dict(mask=m,labels=lab,geom_normal=gn,artist_normal=an,depth_m=z,triangle_ids=ids)
 def compare(cam,t,pred,common):
  z=t['depth_m'];row=dict(camera=cam,sourcePixels=int(t['mask'].sum()),commonPixels=int(common.sum()),arms={});images['current']={'source':ev.matte(t['artist_normal'],t['mask'])}
  for k,(d,n) in pred.items():
   rr=ev.errors(d,z,common);rr.update(ev.coverage(d,z))
   if common.any():
    rr['normalAngularMAEDeg']=float(np.mean(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[common],t['geom_normal'][common]),-1,1)))))
    rr['steps']=ev.steps(d,z,common,t['labels'])
   else:rr['normalAngularMAEDeg']=None;rr['steps']=None
   row['arms'][k]=rr
   images['current'][k]=ev.matte(n,np.isfinite(d));images['current'][k+'-heat']=ev.heat(d,z,common)
  return row
 start=time.monotonic()
 for k,row in enumerate(fr['rows']):
  cam=row['camera'];t=truth(cam);m=t['mask'];pred={};common=m.copy()
  for arm,r in row['arms'].items():
   d=np.load(folder/r['file'])['depth_m'];n=ev.normal_from_depth(d,cam['scale']);pred[arm]=(d,n);world[arm].append(ev.points(d,cam));common &= np.isfinite(d)
  r=compare(cam,t,pred,common);r['inputDepthRegistration']=row['generatedDepthInput']
  # Evaluator-only known-truth gauge diagnostic, NEVER enters candidate or held predictions.
  raw=np.load(folder/f'registered-depth-{k:02d}.npz')['gray'][common];true=t['depth_m'][common].astype(float);rank=float(spearmanr(raw,true).statistic)
  p10,p90=np.quantile(raw,[.1,.9]);x=(raw-p10)/(p90-p10);A=np.c_[x,np.ones(len(x))];opt=np.linalg.lstsq(A,true,rcond=None)[0];a0=max(0.,float(opt[0]));b=float(np.mean(true-a0*x));z=a0*x+b
  r['oracleObservedGaugeDiagnostic']=dict(rawSpearmanNearPositive=rank,unconstrainedTrueAffineScaleMm=float(opt[0]*1000),positiveOracleScaleMm=a0*1000,positiveOracleOffsetMm=b*1000,positiveOracleObservedMAEMm=float(np.mean(np.abs(z-true))*1000),silhouetteOnlyGaugeScaleMm=float(row['gauge']['scalePxPerP10P90']/cam['scale']*1000),silhouetteOnlyGaugeOffsetMm=float(row['gauge']['offsetPx']/cam['scale']*1000),note='Uses observed true actual metric depth only in evaluator; not candidate nor held truth fitting')
  observed.append(r);images[f'obs{k}']=images.pop('current');images[f'obs{k}']['depthInput']=Image.open(fr['inputDepths'][k]['path']).convert('RGB').resize((320,320),Image.Resampling.BILINEAR)
 world={k:(np.concatenate([x[0] for x in v]),np.concatenate([x[1] for x in v])) for k,v in world.items()}
 angles=[(11.25,0),(33.75,0),(20,15),(40,-15),(-25,0),(70,0),(95,0),(-60,0),(135,10)]
 for k,(yaw,elev) in enumerate(angles):
  cam=prep.camera(yaw,elev,320,s);t=truth(cam);pred={};common=t['mask'].copy()
  for arm,(Pts,N) in world.items():
   d,n=ev.splat(Pts,N,cam);pred[arm]=(d,n);common &= np.isfinite(d)
  r=compare(cam,t,pred,common);held.append(r);images[f'held{k}']=images.pop('current')
 def summary(rows):
  result={}
  for arm in ARMS:
   a=[r['arms'][arm] for r in rows]
   result[arm]=dict(meanCommonDepthMAEMm=mean([x['mae_mm'] for x in a if x['mae_mm'] is not None]),meanOwnCoverage=mean([x['true_coverage'] for x in a if x['true_coverage'] is not None]),meanOwnOverdraw=mean([x['overdraw'] for x in a if x['overdraw'] is not None]),meanNormalAngularDeg=mean([x['normalAngularMAEDeg'] for x in a if x['normalAngularMAEDeg'] is not None]),validCommonViewCount=int(sum(x['mae_mm'] is not None for x in a)))
  return result
 O=summary(observed);H=summary(held[:4]);X=summary(held[4:]);A0,A1,N,D,C=ARMS
 def gain(A,new,base,threshold):
  x=A[new]['meanCommonDepthMAEMm'];y=A[base]['meanCommonDepthMAEMm']
  return bool(x is not None and y is not None and x<=(1-threshold)*y)
 gates=dict(bothMapsEligible=True,observedCvsN=gain(O,C,N,.15),observedCvsD=gain(O,C,D,.15),
  heldCvsN=H[C]['validCommonViewCount']==4 and gain(H,C,N,.10),heldCvsD=H[C]['validCommonViewCount']==4 and gain(H,C,D,.10),
  heldCoverage=H[C]['meanOwnCoverage']>=max(H[N]['meanOwnCoverage'],H[D]['meanOwnCoverage'])-.03,
  heldOverdraw=H[C]['meanOwnOverdraw']<=min(H[N]['meanOwnOverdraw'],H[D]['meanOwnOverdraw'])+.03,
  nearFarPositive=all(v['oracleObservedGaugeDiagnostic']['rawSpearmanNearPositive']>0 for v in observed))
 result.update(abstained=False,observed=observed,held=held,observedSummary=O,nearHeldSummary=H,outOfSpanHeldSummary=X,gates=gates,overallNumeric=all(gates.values()),elapsedSeconds=time.monotonic()-start,notes='True near-held common-pixel MAE ignores missing geometry; own coverage and overdraw separate. No mesh, no unseen geometry. Positive oracle gauge diagnostic uses true observed depth only and is never fed back. All actual candidate forward projections same two source views/equal input support.')
 (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 # One concise ordinary source/candidate actual point-clay board with representative observed and held.
 cols=['source',A0,N,D,C];headers=['Actual HJT source','A silhouette','N normal-only','D depth-only','C combined']
 size=190;left=155;w=left+size*len(cols);st=102;h=st+size*7+105;board=Image.new('RGB',(w,h),(24,29,39));dr=ImageDraw.Draw(board);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14);bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
 dr.text((10,12),'Q2/e12 | Actual HJT visible surface: depth + normal cues',font=bold,fill='white')
 dr.text((10,44),'Two fixed generated depth inputs and existing normals; all arms same support. Relative map gauge from silhouette only.',font=font,fill='white')
 for j,l in enumerate(headers):dr.text((left+j*size+5,79),l,font=font,fill='white')
 select=[('obs0','Observed 0°'),('obs1','Observed +45°'),('held0','Held +11.25°'),('held1','Held +33.75°'),('held2','Held +20°/+15°'),('held4','Held −25°'),('held5','Held +70°')]
 for j,(key,label) in enumerate(select):
  y=st+j*size;dr.text((8,y+4),label,font=font,fill='white')
  for i,c in enumerate(cols):board.paste(images[key][c].resize((size-4,size-4),Image.Resampling.LANCZOS),(left+i*size,y+2))
  if key.startswith('obs'):
   im=images[key]['depthInput'].resize((112,112),Image.Resampling.LANCZOS);board.paste(im,(15,y+40));dr.text((8,y+155),'Depth PRIOR',font=font,fill='white')
 y=st+7*size;dr.text((10,y+8),'Observed mean mm: '+ ' | '.join(f'{a.split("-")[0]} {O[a]["meanCommonDepthMAEMm"]:.2f}' for a in cols[1:]),font=font,fill='white')
 dr.text((10,y+31),'Near-held mean mm: '+ ' | '.join(f'{a.split("-")[0]} {H[a]["meanCommonDepthMAEMm"]:.2f}' for a in cols[1:]),font=font,fill='white')
 dr.text((10,y+55),f'Numeric {sum(gates.values())}/{len(gates)} • actual visible points, not a closed head • no original metric gauge in fit',font=font,fill='white')
 board.save(out/'actual-depth-normal-comparison.jpg',quality=92)
 print(json.dumps(dict(observed=O,nearHeld=H,outSpan=X,gates=gates),indent=2,allow_nan=False))
if __name__=='__main__':main()
