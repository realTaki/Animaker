from pathlib import Path
import sys,hashlib,json,time,importlib.util
import numpy as np
D=Path(__file__).resolve().parent;p=D.parents[1]/'researches/Q7/e3/run.py'
sp=importlib.util.spec_from_file_location('manju_q7_guide',p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);t=time.monotonic()
v=m.from_video('Manju');free=m.Free('Manju',m.VIDEOS['Manju']['cut']);Y=np.arange(0,m.VIDEOS['Manju']['cut']-2,2.)
r,ridge=free.curves(v['q'],Y)
print('curve shape',np.asarray(r).shape, np.asarray(ridge).shape)
x,z,_=free.sections(v['q'],Y,np.arange(361)*np.pi/180)
# Explicitly preserve existing Q7's actual outline model; camera reuse is separate.
q={'scope':'Existing Q7/e3 Manju actual source-only coarse guide, derived from historical source video all frames in existing method. This is a weak compatibility-gated outline prior, no true internal geometry, no newly blind role images or per-view camera replacement.','moduleSHA256':hashlib.sha256(p.read_bytes()).hexdigest(),'guideCut':int(m.VIDEOS['Manju']['cut']),'guideRawYOrigin':'Actual figure crown after source Q7 figure() mask crop; absolute alignment from fixed role crown only','frames':list(map(int,v['frames'])),'fittedYaw':list(map(float,v['yaw'])),'coefficientVector':np.asarray(v['q']).tolist(),'curvesRawY':Y.tolist(),'curves':np.asarray(r).tolist(),'ridge':np.asarray(ridge).tolist(),'runtimeSec':time.monotonic()-t,'threeFramesPercent':float(v['three_frames']),'halfTurnPercent':float(v['half_turn'])}
(D/'coarse-guide.json').write_text(json.dumps(q,indent=2)+'\n');print('real guide',q['runtimeSec'],q['threeFramesPercent'],q['halfTurnPercent'])
