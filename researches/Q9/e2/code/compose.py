"""One actual source/A/B geometry and native comparison, stored aggregate result, no fitting."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent;O=R/'evaluation';N=O/'native'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=load(O/'physical-result.json');r=load(O/'readback.json');c=load(R/'candidate'/'build-receipt.json')
 assert p['freezeSHA256']==r['freezeSHA256']==sha(R/'candidate'/'freeze.json') and c['rejectedDiagnostic']
 im=Image.new('RGB',(1670,1702),(24,30,41));d=ImageDraw.Draw(im);F='/usr/share/fonts/truetype/dejavu/';bf=ImageFont.truetype(F+'DejaVuSans-Bold.ttf',26);f=ImageFont.truetype(F+'DejaVuSans.ttf',21);sm=ImageFont.truetype(F+'DejaVuSans.ttf',17)
 d.text((12,8),'Q9/e2 | Actual native elbow corrective: restored volume, new sleeve crossings → FAIL',font=bf,fill='white')
 d.text((12,48),'Pilot R194 actual native clips. Held local volume error −83.6%; held section area error −64.4%; no added geometry.',font=f,fill=(225,233,239))
 d.text((12,80),'B is the exact rejected one-pose inverse-Preserve-Volume shape (sleeve max 54.98 mm > 50 mm; no correction re-tuning).',font=sm,fill=(225,233,239))
 for i,lab in enumerate(['A · native LBS','B · native corrective','A · dressed shape','B · dressed shape','A · bare skin shape','B · bare skin shape']):
  d.text((169+i*249,113),lab,font=sm,fill='white')
 inputs=[]
 for k,row in enumerate(p['rows']):
  q=row['clip'];y=140+k*253;who='TRAIN' if k==0 else 'HELD';a=row['arms']['A']['material']['volumeRatio'];b=row['arms']['B']['material']['volumeRatio'];new=sum(v['new'] for v in row['strictPairChanges'].values())
  d.text((10,y+25),q.replace('_Loop',''),font=f,fill='white');d.text((10,y+55),f"{who} {row['angleDeg']:.1f}°",font=sm,fill=(225,233,239))
  d.multiline_text((10,y+86),f"Slab volume\n{100*a:.0f}% → {100*b:.0f}%\nNew strict\npairs: {new}",font=sm,fill=(244,175,131),spacing=5)
  for i,(arm,mode) in enumerate([('A','native'),('B','native'),('A','dressed'),('B','dressed'),('A','skin'),('B','skin')]):
   pp=N/f'{arm}-{q}-native.png' if mode=='native' else O/f'physical-{arm}-{q}-{mode}.png';v=Image.open(pp).convert('RGB');inputs.append(dict(clip=q,arm=arm,mode=mode,sha256=sha(pp)))
   im.paste(v.resize((241,241),Image.Resampling.LANCZOS),(169+i*249,y))
 d.text((12,1666),'Volume = real closed distal material slab only, relative to source rest. Native material renders plus actual indexed clay diagnostics; no whole-arm/character guarantee.',font=sm,fill=(225,233,239))
 path=O/'actual-comparison.jpg';im.save(path,quality=94)
 result=dict(scope='Actual native Pilot R194 one-pose local corrective, exact rejected diagnostic. No posed truth beyond physical preservation; native and indexed actual screenshots. All held evaluated once, no retune.',sourceSHA256=c['sourceSHA256'],candidateSHA256=c['candidateSHA256'],candidateFreezeSHA256=sha(R/'candidate'/'freeze.json'),buildReceiptSHA256=sha(R/'candidate'/'build-receipt.json'),physicalResultSHA256=sha(O/'physical-result.json'),readbackSHA256=sha(O/'readback.json'),boardSHA256=sha(path),prefitSafetyGatePassed=False,gates=dict(prefitBoundAndNormalGuard=False,exactSourceAndNoChangeZones=c['allOldBinaryAndAccessorsExact'] and c['allOldSceneAnimationsExact'] and c['sourceTopologyAndWeightsExact'],**p['heldPhysicalGates'],ordinaryNativeReadback=r['actualNativeGate']),authorVisualPass=False,authorVisualWhy='Actual bare elbow becomes fuller and less pinched but the outer radius is still angular; on several held bends B thickens the outer sleeve, changing its existing lace/crease profile. That is a clear volume-versus-layered-shape tradeoff, not a consistently better actual silhouette. No reference-quality target posed, and true new intersections disqualify the proposal even where visual effect appears small.',strictOverall=False,heldAggregate=p['heldAggregate'],newPairsHeld={x['clip']:{k:v['new'] for k,v in x['strictPairChanges'].items()} for x in p['rows'] if x['role']=='held'})
 (O/'result.json').write_text(json.dumps(result,indent=2));(O/'board-receipt.json').write_text(json.dumps(dict(boardSHA256=sha(path),resultSHA256=sha(O/'result.json'),actualInputs=inputs),indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
