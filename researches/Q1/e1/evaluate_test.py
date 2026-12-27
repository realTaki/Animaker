"""Open sealed test and known truth AFTER validation-only selections frozen.
No fitting or threshold retuning uses test or known truth. Optional leave-one-
region diagnostic is post-hoc analysis only and cannot change saved selection."""
from pathlib import Path
import json,hashlib,struct
import numpy as np
from PIL import Image,ImageDraw
from solver import reconstruct,marker_score,outline_score,fit,camera
D=Path(__file__).resolve().parent;sel=json.load(open(D/'frozen-validation-decisions.json'));obs=json.load(open(D/'observed_input.json'));truth=json.load(open(D/'known_truth.json'));assert hashlib.sha256((D/'observed_input.json').read_bytes()).hexdigest()==sel['observedInputSHA'];assert hashlib.sha256((D/'source_masks.npz').read_bytes()).hexdigest()==sel['sourceMasksSHA'];r=obs['roster'];center=np.array(obs['origin']);masks=np.load(D/'source_masks.npz')['masks'];nom=np.array([i['nominal']for i in r]);true=np.array(truth['yaw']);test=np.array([i['frame']for i in r if i['split']=='test']);train=np.array([i['frame']for i in r if i['split']=='train'])
# Read actual independent exported GLB geometry, compare to authored truth.
B=(D/'known_original_mesh.glb').read_bytes();j=struct.unpack_from('<I',B,12)[0];g=json.loads(B[20:20+j]);b=B[28+j:]
def ac(i,dt,k):
 a=g['accessors'][i];v=g['bufferViews'][a['bufferView']];return np.frombuffer(b,dt,count=a['count']*k,offset=v['byteOffset']).reshape(-1,k)
P=ac(0,'<f4',3).astype(float)*[1000,-1000,1000];F=ac(2,'<u4',1).reshape(-1,3)[:,[0,2,1]];native=np.load(D/'known_original_mesh.npz');assert np.array_equal(F,native['faces']);assert np.max(abs(P-native['verts']))<1e-5
E=np.sort(np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1);U,inc=np.unique(E,axis=0,return_counts=True);geometry=dict(triangles=len(F),vertices=len(P),euler=len(P)-len(U)+len(F),exactTriangleOrder=True,maxPositionErrorFromGLB=float(np.max(abs(P-native['verts']))),badEdges=int((inc!=2).sum()))
def ae(a,idx):
 d=abs((a[idx]-true[idx]+180)%360-180);return dict(n=len(d),mae=float(d.mean()),median=float(np.median(d)),p90=float(np.quantile(d,.9)),max=float(d.max()))
out={}
for scenario,v in sel['scenarios'].items():
 records=obs['scenarios'][scenario];results={}
 for mode,rr in v['models'].items():
  q=np.array(rr['q']);a=nom+np.array(rr['correction']);xyz=rr['landmarks'];mf=marker_score(records,r,center,q,xyz,'test');of=outline_score(masks,r,center,q,'test')
  results[mode]=dict(yaw=a.tolist(),trueYawTest=ae(a,test),trueYawTrain=ae(a,train),testFeature=mf,testOutline=of,validation=v['models'][mode]['validationFeature']['check'],validationOutline=v['models'][mode]['validationOutline']['metrics']['all'])
 # Oracle known true camera uses exact truth for reference-only diagnostics.
 # Camera fitted from markers under this model is meaningfully separate.
 ro=[dict(r0,nominal=float(true[r0['frame']]))for r0 in r]
 x=reconstruct(records,ro,center,np.zeros(7));oracle=dict(testFeature=marker_score(records,ro,center,np.zeros(7),x,'test'),testOutline=outline_score(masks,ro,center,np.zeros(7),'test'))
 # Model instability by anatomical sector, TRAIN only. Explicitly post hoc
 # diagnostic, cannot modify earlier frozen gate. A false acceptance is a
 # failed method experiment, not an invitation to tune the already-open test.
 sens=[]
 for group in range(4):
  rr=[o for o in records if not(o['region']==group and o['role']=='camera')]
  fit0=fit(rr,r,center);a=nom+camera(nom,np.array(fit0['parameters']))[1];diff=a-np.array(results['feature']['yaw']);sens.append(dict(omittedSector=group,q=fit0['parameters'],maxAbsDeltaFromAll=float(abs(diff).max()),testTruth=ae(a,test)))
 selected=v['selection'];better=results[selected]['trueYawTest']['mae']<results['nominal']['trueYawTest']['mae']-.05
 out[scenario]=dict(selected=selected,selectedTruePoseImproved=better,validationGates=v['validationGates'],models=results,oracle=oracle,postHocLeaveRegionSensitivity=sens)
 print(scenario,selected,'test yaw',results['nominal']['trueYawTest'],results['feature']['trueYawTest'],'test check/sil',[(k,round(z['testFeature']['check']['mean'],3),round(z['testOutline']['metrics']['all']['mean'],3))for k,z in results.items()],'oracle',oracle['testFeature']['check']['mean'],oracle['testOutline']['metrics']['all']['mean'],'postHoc leave',[(z['omittedSector'],round(z['maxAbsDeltaFromAll'],2))for z in sens],flush=True)
receipt=dict(scope='Known truth evaluation opened only after frozen validation-only selection. No retune. Post-hoc TRAIN leave-region tests cannot change selection. Original mesh independent, known exact upright orthographic cameras; marker drift intentionally violates rigid landmark hypothesis, actual silhouettes unchanged.',frozenDecisionSHA=hashlib.sha256((D/'frozen-validation-decisions.json').read_bytes()).hexdigest(),knownTruthSHA=hashlib.sha256((D/'known_truth.json').read_bytes()).hexdigest(),geometryProof=geometry,scenarios=out)
(D/'actual-known-camera-test-receipt.json').write_text(json.dumps(receipt,separators=(',',':')))
# Show actual true vs nominal/fitted residuals in degrees and test-only metrics.
W,H=1160,685;board=Image.new('RGB',(W,H),'#1d2937');dr=ImageDraw.Draw(board);dr.text((12,9),'KNOWN 3D FIXTURE: SEALED TEST REVEALED AFTER VALIDATION CHOICE / TRUE YAW ERROR & OBSERVATION RESIDUALS',fill='white')
color=['#f0b18a','#36cbd7'];x0=72;x1=700;h=179
for j,(scenario,v) in enumerate(out.items()):
 y0=50+j*204
 dr.text((10,y0-18),scenario+' | validation selected '+v['selected'],fill='white')
 for rv in r:
  if rv['split']=='test':
   x=x0+(x1-x0)*rv['nominal']/360;dr.rectangle([x-4,y0,x+4,y0+h],fill='#33485a')
 for q in [-12,-8,-4,0,4,8,12]:
  y=y0+h/2-q*h/26;dr.line([x0,y,x1,y],fill='#425264');dr.text((9,y-6),str(q)+'deg',fill='#bdcad5')
 for k,(key,vv)in enumerate(v['models'].items()):
  e=np.array(vv['yaw'])-true;points=[(x0+(x1-x0)*a/360,y0+h/2-d*h/26)for a,d in zip(nom,e)];dr.line(points,fill=color[k],width=3)
  z=vv['trueYawTest'];x=730+k*205;dr.text((x,y0+5),key,fill=color[k]);dr.text((x,y0+25),f'test true MAE {z["mae"]:.3f} deg',fill='white');dr.text((x,y0+44),f'p90 {z["p90"]:.3f}',fill='white')
  dr.text((x,y0+66),f'test markers {vv["testFeature"]["check"]["mean"]:.3f}px',fill='white');dr.text((x,y0+86),f'test outline {vv["testOutline"]["metrics"]["all"]["mean"]:.3f}px',fill='white')
 dr.text((730,y0+112),'truth pose texture marker test: '+f'{v["oracle"]["testFeature"]["check"]["mean"]:.3f}px',fill='#a6bacf')
 dr.text((730,y0+125),'truth camera outline: '+f'{v["oracle"]["testOutline"]["metrics"]["all"]["mean"]:.3f}px',fill='#a6bacf')
 dr.text((730,y0+146),'leaf-region sensitivity worst: '+f'{max(z["maxAbsDeltaFromAll"]for z in v["postHocLeaveRegionSensitivity"]):.2f} deg',fill='#debd99')
board.save(D/'known-camera-actual-results.jpg',quality=94)
