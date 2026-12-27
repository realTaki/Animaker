"""Open Q1/e2 held TEST metrics and known truth only after both gates frozen.
No new optimizer/threshold selection. Output true angle error, decision risks
and conditional-calibrated coverage on the independently seeded cases."""
from pathlib import Path
import json,hashlib,struct
import numpy as np
from PIL import Image,ImageDraw
from solver import marker_score,outline_score
D=Path(__file__).resolve().parent;pr=json.load(open(D/'preregister.json'));source=json.load(open(D/'source-freeze.json'));freeze=json.load(open(D/'frozen-all-validation-decisions.json'));assert freeze['sourceFreezeSHA']==hashlib.sha256((D/'source-freeze.json').read_bytes()).hexdigest()
assert source['preregisterSHA']==hashlib.sha256((D/'preregister.json').read_bytes()).hexdigest()
cases=[];geometry={}
def mae(x,t,ix):
 d=abs((x[ix]-t[ix]+180)%360-180);return dict(n=len(d),mae=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)),max=float(d.max()))
for seed in pr['source_seeds']:
 p=D/f'seed-{seed}';obs=json.load(open(p/'observed.json'));t=json.load(open(p/'truth.json'))
 for fn,sha in source['sources'][str(seed)].items():assert hashlib.sha256((p/fn).read_bytes()).hexdigest()==sha
 # Independent standard GLB byte parse vs actual generated indexed mesh.
 b=(p/'mesh.glb').read_bytes();n=struct.unpack_from('<I',b,12)[0];g=json.loads(b[20:20+n]);blob=b[28+n:]
 def ac(i,dt,k):
  a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];return np.frombuffer(blob,dt,count=a['count']*k,offset=v['byteOffset']).reshape(-1,k)
 P=ac(0,'<f4',3).astype(float)*[1000,-1000,1000];F=ac(2,'<u4',1).reshape(-1,3)[:,[0,2,1]];native=np.load(p/'mesh.npz');assert np.array_equal(F,native['faces']);assert np.max(abs(P-native['verts']))<1e-5
 E=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1);U,cnt=np.unique(E,axis=0,return_counts=True);geometry[str(seed)]=dict(vertices=len(P),triangles=len(F),euler=len(P)-len(U)+len(F),badEdges=int((cnt!=2).sum()),maxPositionDelta=float(np.max(abs(P-native['verts']))),exactIndex=True)
 r=obs['roster'];center=np.array(obs['origin']);nom=np.array([u['nominal']for u in r]);true=np.array(t['actualYaw']);test=np.array([u['frame']for u in r if u['split']=='test']);assert len(test)==12;masks=np.load(p/'masks.npz')['masks']
 for scenario,ss in freeze['cases'][str(seed)].items():
  data=obs['scenarios'][scenario];out={}
  for mode,v in ss['models'].items():
   q=np.array(v['q']);yaw=nom+np.array(v['correction']);tf=marker_score(data,r,center,q,v['landmarks'],'test');to=outline_score(masks,r,center,q,'test')
   out[mode]=dict(trueYawTest=mae(yaw,true,test),trueYawAll=mae(yaw,true,np.arange(len(yaw))),testMarker=tf,testOutline=to,yaw=yaw.tolist())
  p0=out['prior']['trueYawTest']['mae'];p1=out['feature']['trueYawTest']['mae'];benefit=p0-p1
  c=dict(seed=seed,scenario=scenario,fitBenefitDegrees=benefit,trueCategory='beneficial'if benefit>.05 else 'harmful'if benefit<-.05 else 'indifferent',oldSelectFeature=ss['oldSelectFeature'],newSelectFeature=ss['newSelectFeature'],originalGates=ss['originalGates'],extendedGates=ss['extendedGates'],methods=out)
  cases.append(c);print(seed,scenario,'true prior / feature',round(p0,3),round(p1,3),c['trueCategory'],'old/new selected',c['oldSelectFeature'],c['newSelectFeature'],'sensitivity',ss['extendedGates']['maxLeaveSectorYawDifferenceDeg'],flush=True)
def aggregate(cases,gate):
 a=[c for c in cases if c[gate]];b=np.array([c['methods']['feature'if c[gate]else'prior']['trueYawTest']['mae']for c in cases]);sc=np.array([c['methods']['feature']['trueYawTest']['mae']for c in a]);fa=sum(c[gate]and c['trueCategory']!='beneficial'for c in cases);hard=sum(c[gate]and c['trueCategory']=='harmful'for c in cases);fr=sum(not c[gate]and c['trueCategory']=='beneficial'for c in cases);ben=sum(c['trueCategory']=='beneficial'for c in cases);harm=sum(c['trueCategory']=='harmful'for c in cases);neutral=len(cases)-ben-harm
 return dict(nCases=len(cases),selected=len(a),coverage=len(a)/len(cases),beneficialProposals=ben,harmfulProposals=harm,indifferentProposals=neutral,falseAcceptNonbeneficial=fa,falseAcceptHarmful=hard,falseRejectBeneficial=fr,trueMeanAbsYawDegrees=float(b.mean()),selectedOnlyTrueMeanAbsYawDegrees=float(sc.mean())if len(sc)else None,selectedOnlyPriorMAE=float(np.mean([c['methods']['prior']['trueYawTest']['mae']for c in a]))if len(a)else None,priorAllMAE=float(np.mean([c['methods']['prior']['trueYawTest']['mae']for c in cases])),alwaysFeatureAllMAE=float(np.mean([c['methods']['feature']['trueYawTest']['mae']for c in cases])))
res={}
for name in ['all','rigid','single-region-slide','multi-region-inconsistent']:
 q=[c for c in cases if name=='all'or c['scenario']==name];res[name]={'original':aggregate(q,'oldSelectFeature'),'extended':aggregate(q,'newSelectFeature')}
out=dict(scope='Q1/e2 genuinely new source geometries. Logical test evaluated only after all original/extended validation choices frozen. No threshold retune. False accept means selected non-beneficial proposal(over .05deg required), harmful subset reported. Macro means across cases, not independent statistical CI. 4-degree threshold exploratory.',preRegisterSHA=source['preregisterSHA'],sourceFreezeSHA=freeze['sourceFreezeSHA'],decisionFreezeSHA=hashlib.sha256((D/'frozen-all-validation-decisions.json').read_bytes()).hexdigest(),geometryProof=geometry,cases=cases,aggregate=res)
(D/'actual-held-replication-receipt.json').write_text(json.dumps(out,separators=(',',':')))
print('aggregate',json.dumps(res,indent=1),flush=True)
# clear actual per-case selected true angular errors and risk/coverage.
W=1090;rowH=37;H=650;im=Image.new('RGB',(W,H),'#1c2f3b');dr=ImageDraw.Draw(im);dr.text((10,8),'Q1/e2 NEW SOURCE GEOMETRIES: ACTUAL 12-CASE VALIDATION CHOICES VS INDEPENDENT TRUE YAW',fill='white')
dr.text((10,28),'Raw true TEST angular MAE (degrees). Cyan fitted, orange nominal. Right: old gate / exploratory abstention gate.',fill='#c8d7df')
X0=340;X1=732;maxError=max(c['methods'][m]['trueYawTest']['mae']for c in cases for m in ['prior','feature']);scale=(X1-X0)/max(7,maxError+1)
for j,c in enumerate(cases):
 y=58+j*rowH;dr.text((10,y+5),str(c['seed'])+' / '+c['scenario'],fill='white');prior=c['methods']['prior']['trueYawTest']['mae'];feature=c['methods']['feature']['trueYawTest']['mae'];dr.rectangle([X0,y,X0+scale*prior,y+10],fill='#f4a76f');dr.rectangle([X0,y+14,X0+scale*feature,y+24],fill='#42c7dd');dr.text((X0+scale*prior+6,y),f'{prior:.2f}',fill='white');dr.text((X0+scale*feature+6,y+14),f'{feature:.2f}',fill='white')
 for k,key in enumerate(['oldSelectFeature','newSelectFeature']):
  yes=c[key];bad=yes and c['trueCategory']=='harmful';wrong=(not yes)and c['trueCategory']=='beneficial';col='#d94c44'if bad else '#efbc63'if wrong else '#68b991';text0='CALIBRATE'if yes else 'ABSTAIN';x=790+k*145;dr.rectangle([x,y+2,x+130,y+24],fill=col);dr.text((x+4,y+6),text0,fill='#17222a')
 if j%3==2:dr.line([10,y+31,W-20,y+31],fill='#475e6b')
a=res['all']['original'];b=res['all']['extended'];y=58+len(cases)*rowH+10
for i,(label,z) in enumerate([('Original image gates',a),('New abstention rule',b)]):
 x=15+540*i;dr.text((x,y),label,fill='white');dr.text((x,y+18),f'Selected: {z["selected"]}/{z["nCases"]} | harmful acceptance {z["falseAcceptHarmful"]} | missed benefit {z["falseRejectBeneficial"]}',fill='white')
 dr.text((x,y+38),f'True chosen angular MAE {z["trueMeanAbsYawDegrees"]:.3f}° | calibrated-only {z["selectedOnlyTrueMeanAbsYawDegrees"]:.3f}°' if z['selectedOnlyTrueMeanAbsYawDegrees'] is not None else f'True chosen angle {z["trueMeanAbsYawDegrees"]:.3f}° | no calibrations',fill='#bcdde2')
dr.text((14,H-28),'4° is a preregistered exploratory signal, not universal; severity hypothesis evaluated on new known geometry and noise, no retune.',fill='#d8c0a2')
im.save(D/'actual-new-calibration-results.jpg',quality=94)
