"""Actual prospective camera-only-selected source X holdouts. No native model or new target fit."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
A=Path(sys.argv[2]);old=json.loads((A/'source-result.json').read_text());h=json.loads((A/'source-terminal-diagnostic.json').read_text())
q=json.loads((D/'results/face-qualification-frozen.json').read_text());o=json.loads((D/'target-observations.json').read_text());assert sha(D/'results/face-qualification-frozen.json')==o['frozenFaceEligibilitySHA']
assert set(map(int,o['points']))==set(q['cameraNominal']['qualifiedFrames'])
Y=old['eyeOriginConditionalM'][1];variants=[]
for i,v in enumerate([q['cameraNominal']]+q['otherCameraVariants']):
 rr=[]
 for row in v['freshRows']:
  f=row['frame'];x={'frame':f,'priorFaceOnlyEligibility':row['cameraGate'],'targetObserved':str(f)in o['points'],'targets':{}}
  if row['cameraGate']and str(f)in o['points']:
   z=row['camera'];C=Camera(z['target_m'],z['picture_height_m'],yaw=z['yaw_deg'],pitch=z['pitch_deg'],size=(z['pixels'][1],z['pixels'][0]))
   for k,u in o['points'][str(f)].items():
    p=h['targets'][k]['horizontalCameraSensitivity'][i];assert p['cameraOmitted']==v['priorOmitted']and p['initialization']==v['priorInitialization']
    xz=p['xz'];proj=float(projection_jacobian(C,np.array([xz[0],Y,xz[1]]))[0][0]);x['targets'][k]={'sourceXY':u,'frozenProjectionX':proj,'errorXpx':proj-u[0]}
  rr.append(x)
 target={}
 for k in h['targets']:
  er=[abs(x['targets'][k]['errorXpx'])for x in rr if k in x['targets']]
  target[k]={'qualifiedVisibleCount':len(er),'heldAbsPx':er,'heldRMSPx':float(np.sqrt(np.mean(np.asarray(er)**2)))if er else None,'partialXGate':len(er)>=3 and max(er)<=8}
 variants.append({'priorOmitted':v['priorOmitted'],'priorInitialization':v['priorInitialization'],'priorCameraEarGate':v['priorCameraEarGate'],'faceOnlyQualifiedFrames':v['qualifiedFrames'],'rows':rr,'targets':target})
res={'scope':'New prelocked source-only camera abstention policy, no target fitting. Previous all-five strict negative separate. Partial horizontal only, native Y never observed.','faceEligibilitySHA':sha(D/'results/face-qualification-frozen.json'),'targetObservationSHA':sha(D/'target-observations.json'),'nominal':variants[0],'otherPriorVariants':variants[1:],'qualifyingVariantCount':{k:sum(v['priorCameraEarGate'] and v['targets'][k]['partialXGate']for v in variants)for k in h['targets']}}
(D/'results/fresh-horizontal-qualification.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
print(res['nominal']['targets'],res['qualifyingVariantCount'])
