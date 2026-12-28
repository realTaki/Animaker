"""Single actual native/physical hand comparison and aggregate result, no fit/retune."""
import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
R=Path(__file__).resolve().parent;O=R/'evaluation';D=O/'raster';N=O/'native'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=load(O/'physical.json');b=load(O/'bvh.json');r=load(O/'raster.json');n=load(O/'native-readback.json');c=load(O/'cuff-readback.json');t=load(R/'candidate'/'native-receipt.json');f=load(R/'candidate'/'B-build.json');assert p['freezeSHA256']==b['freezeSHA256']==n['candidateFreezeSHA256']==c['freezeSHA256']==sha(R/'candidate'/'freeze.json')
 im=Image.new('RGB',(1280,2076),(25,30,42));dr=ImageDraw.Draw(im);fonts='/usr/share/fonts/truetype/dejavu/';bf=ImageFont.truetype(fonts+'DejaVuSans-Bold.ttf',24);font=ImageFont.truetype(fonts+'DejaVuSans.ttf',19);sm=ImageFont.truetype(fonts+'DejaVuSans.ttf',16)
 dr.text((12,9),'Q9/e9 | True editable hand cage vs existing carved topology — strict FAIL',font=bf,fill='white')
 dr.text((12,45),'Source 8,846T; A and B 3,750T each; B original 460V / 446 quads and same actual 130-edge cuff.',font=font,fill=(222,231,239))
 dr.text((12,74),'Actual held joint-band p95: 42.35° → 29.93° (−29.3%); thumb/web crossings and shape/pose gate fail.',font=sm,fill=(230,185,139))
 arm=['source','A','B'];labels=['Actual source R194','A · constrained QEM','B · semantic cage','B · original cage / native']
 for i,k in enumerate(labels):dr.text((148+i*280,107),k,font=sm,fill='white')
 rows=[
  ('Bind dorsal', 'bind','dorsal',False,'B-low-dorsal.png'),
  ('Bind ¾ clay','bind','oblique+',False,'B-low-oblique+.png'),
  ('Bind true wire','bind','dorsal',True,'B-low-lateral.png'),
  ('Held open','Jump_Loop','dorsal',False,None),
  ('Held sprint','Sprint_Loop','oblique+',False,None),
  ('Held glove','Idle_Glove','oblique+',False,None),
  ('Held grip','Shot','oblique+',False,None),
  ('Native grip','Shot','dorsal','native',None)]
 inputs=[]
 for j,(lab,clip,view,mode,low) in enumerate(rows):
  y=136+j*238;actual=next(x for x in p['rows'] if x['clip']==clip)
  dr.text((8,y+35),lab,font=font,fill='white')
  if j in (0,3,4,5,6):
   cnt=[actual['arms'][k]['contact']['selfPairs'] for k in arm]
   dr.multiline_text((8,y+66),f"Strict self\nS / A / B\n{cnt[0]} / {cnt[1]} / {cnt[2]}",font=sm,fill=(231,166,128),spacing=4)
  for i,k in enumerate(arm):
   path=N/f'{k}-{clip}-{view}.png' if mode=='native' else D/f'{k}-{clip}-{view}{"-wire" if mode else ""}.png';q=Image.open(path).convert('RGB');inputs.append(dict(arm=k,clip=clip,view=view,kind='native' if mode=='native' else 'wire' if mode else 'actual indexed clay',sha256=sha(path)))
   im.paste(q.resize((230,230),Image.Resampling.LANCZOS),(148+i*280,y))
  if low:
   z=D/low
  elif j==7:
   # Extra real stock material render of B in actual grip (no shape change).
   z=N/'B-bind-lateral.png'
  else:
   z=N/f'B-{clip}-dorsal.png'
  q=Image.open(z).convert('RGB');im.paste(q.resize((230,230),Image.Resampling.LANCZOS),(988,y));inputs.append(dict(arm='B',kind='actual low author cage'if low else 'ordinary native material',file=z.name,sha256=sha(z)))
 dr.text((10,2046),'Native actual renders and true indexed clay/wire. Private peer topology image is inspiration only; no original image duplicated.',font=sm,fill=(220,229,238))
 path=O/'actual-comparison.jpg';im.save(path,quality=94)
 topo=all(x['V']==1941 and x['T']==3750 and x['Euler']==1 and x['boundaryCount']==1 and x['boundaryEdges']==130 and x['nonmanifold']==0 and x['degenerate']==0 for k,x in p['actualTopo'].items() if k in 'AB')
 native=all(x['exactOriginalRigAndAnimations'] and x['allUnrelatedTorsoAttributesAndDirectedFacesExact'] and x['exactOtherSourceScene'] for x in t.values()) and n['actualNativeGate']
 cuffs=all(x['sameSourceCuffPoseMaxMm']==0 for a in c['rows'].values() for x in a.values())
 gates=dict(matchedConnectedTopologyAndExactCuff=topo and cuffs,standardNativeExportAndUnrelated=native,restShape=b['restShapeGate'],restFeature=p['featureGate'],restSilhouetteGap=r['silhouetteGapGate'],heldNativeMotion=b['heldMotionGate'],actualContacts=p['contactGate'],comparativeJointBandRoughness=p['foldAggregate']['roughnessGate'])
 result=dict(scope='One exact source/A/B actual connected hand matched comparison; current source is not a final art target. All numeric and native view gates same prereg, B original low root geometry and exact held diagnostic retained; no new optimization.',candidateFreezeSHA256=p['freezeSHA256'],actualNative=t,poseGeometrySHA256=sha(O/'physical.json'),bvhSHA256=sha(O/'bvh.json'),nativeReadbackSHA256=sha(O/'native-readback.json'),cuffSHA256=sha(O/'cuff-readback.json'),rasterSHA256=sha(O/'raster.json'),boardSHA256=sha(path),gates=gates,numericPass=sum(gates.values()),numericGateCount=len(gates),visualPass=False,visualWhy='B has a recognizable five-finger low cage and maintains open interdigit negative space; actual B smooths much of dorsal knuckle crease and rounds fingers. But thumb root/web shows a pinched/notched diagonal connection in physical clay and B held grip shape is anatomically less round, with actual thumb width error and new palm/thumb self crossings. Geometry source shape and native motion gates fail despite fixed matched budget. A preserves the actual source shape much more closely. User peer image is not actual source truth.',overall=False,heldRoughness=p['foldAggregate'],meanBindSilhouetteIoUB=r['meanBindIoUB'],actualSourceCuffPoseExact=True,optionalEditExecuted=False)
 (O/'result.json').write_text(json.dumps(result,indent=2));(O/'board-receipt.json').write_text(json.dumps(dict(actualInputHashes=inputs,boardSHA256=sha(path),resultSHA256=sha(O/'result.json')),indent=2));print(gates,sum(gates.values()),len(gates),sha(path))
if __name__=='__main__':main()
