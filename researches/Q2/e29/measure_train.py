"""Actual source-observed 0/+90 only. No held image or native source array reads."""
from pathlib import Path
import json,numpy as np,sys,hashlib,csv
from PIL import Image
R=Path(__file__).resolve().parent;E=R.parent/'e27';sys.path.insert(0,str(E))
from evaluator import glb,section,Camera,combine
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(E/'candidate/Fit.json')=='4685695edc7612cf818dbf4b37c6d3f07d40d738d41d62021c43ffb74c284c7a'
assert sha(E/'candidate/Fit.glb')=='83731cc24b6f31371b1eb037c33cca110f08dfdb3b581508cd9993a687f84f13'
P0,F0,M=glb(E/'candidate/Fit.glb',E/'candidate/Fit.obj');s=next(a for a in P0 if a['name']=='Surface')
rec=json.loads((E/'train/receipt.json').read_text());job=json.loads((E/'train/Job.repaired.json').read_text());pt=job['points'];cam=rec['train']['0']['camera'];T=np.array(cam['target_m']);S=cam['pixels_per_metre_at_target'];ox=(pt['left'][0]+pt['right'][0])/2;oy=(pt['left'][1]+pt['right'][1])/2;W=(pt['right'][0]-pt['left'][0])/2;H=pt['chin'][1]-oy
factor=W/(S*.075);z0=section(s['P'],s['F'],0)[:,2].max();off=np.array([T[0]+(ox-240)/S,T[1]+(240-oy)/S,T[2]+(240-job['profile'][0][0])/S-z0*factor]);P=s['P']*factor+off
m=np.asarray(Image.open(E/'train/0-owner.png')).astype(int)-1;n=np.asarray(Image.open(E/'train/90-owner.png')).astype(int)-1
A=np.asarray(Image.open(E/'train/0-aperture-observed.png'))>0
y,x=np.where(A);iris=np.where(np.isin(m,[12,26]));iris2=np.where(np.isin(m,[13,28]))
rho=lambda a:float(a/W)
p=json.loads((E/'candidate/Fit.json').read_text())['parameters']
params={r['parameter']:r for r in csv.DictReader((E/'upstream/Parameters.csv').open())}
keys=['height','eyeX','eyeW','eyeH','irisW','irisDX','irisDY','slant','corner','noseAt','nose','mouthAt','mouth','jaw','taper','chinEase','jawArc','faceArc','temple','foreSet','chinSet','maskTop','maskBack','earBase','earReach','neckCut','jawSet']
mapped={k:{'applied':p.get(k),'documented':params[k]} for k in keys}
semantic=[
 {'feature':'Eye-level half-width W','observedPx':W,'observedMM':W/S*1000,'normalizedW':1,'provenance':'front actual skin owner row at eye level; gauge, not adjustable'},
 {'feature':'Eye-to-chin H','observedPx':H,'observedMM':H/S*1000,'normalizedW':rho(H),'control':'height','applied':p['height'],'provenance':'front actual chin'},
 {'feature':'Apparent full anterior vertical extent','observedPx':pt['chin'][1]-(np.where(m==0)[0].min()+.5),'normalizedW':rho(pt['chin'][1]-(np.where(m==0)[0].min()+.5)),'provenance':'actual partial native source, not complete hidden skull; maskTop is cutoff'},
 {'feature':'Paired eye aperture center distance, inferred common corners','observedPx':2*((pt['inner'][0]+pt['outer'][0])/2-ox),'normalizedW':rho(2*((pt['inner'][0]+pt['outer'][0])/2-ox)),'control':'eyeX*2','applied':p['eyeX']*2,'provenance':'front actual visible aperture with inferred canthi from e27'},
 {'feature':'Iris owner pixel-center separation','observedPx':float(iris[1].mean()-iris2[1].mean()),'normalizedW':rho(iris[1].mean()-iris2[1].mean()),'control':'2*(eyeX+irisDX) proxy','applied':2*(p['eyeX']+p['irisDX']),'provenance':'front actual visible iris/glint, not hidden full ellipse centroid'},
 {'feature':'Aperture width between shared inferred canthi','observedPx':pt['outer'][0]-pt['inner'][0],'normalizedW':rho(pt['outer'][0]-pt['inner'][0]),'control':'eyeW','applied':p['eyeW'],'provenance':'front source-visible owner/pigment mask with 1px inferred end extensions'},
 {'feature':'Aperture vertical height at middle column','observedPx':pt['lower'][1]-pt['upper'][1],'normalizedW':rho(pt['lower'][1]-pt['upper'][1]),'control':'eyeH','applied':p['eyeH'],'provenance':'actual observed optical edge, not eyelash tips'},
 {'feature':'Iris visible width proxy','observedPx':pt['limbus'][0]-pt['iris'][0],'normalizedW':rho(2*(pt['limbus'][0]-pt['iris'][0])),'control':'irisW','applied':p['irisW'],'provenance':'half width from source visible bbox; full iris depth/hidden contour unknown'},
 {'feature':'Nose height','observedPx':pt['nose'][1]-oy,'normalizedH':(pt['nose'][1]-oy)/H,'control':'noseAt','applied':p['noseAt'],'provenance':'actual native source nose pixel'},
 {'feature':'Mouth height','observedPx':pt['lip'][1]-oy,'normalizedH':(pt['lip'][1]-oy)/H,'control':'mouthAt','applied':p['mouthAt'],'provenance':'actual closed source mouth pigment; nonobservable lip topology'},
 {'feature':'Mouth width proxy','observedPx':2*(pt['mouth'][0]-pt['lip'][0]),'normalizedW':rho(2*(pt['mouth'][0]-pt['lip'][0])),'control':'mouth','applied':p['mouth'],'provenance':'actual pigment extent, not lip surface'},
 {'feature':'Visible profile bridge to iris gap','observedPx':job['profile'][1][0]-job['profile'][0][0],'normalizedW':rho(job['profile'][1][0]-job['profile'][0][0]),'control':'orbitZ/socketSet/irisInset jointly, not directly invertible','provenance':'actual visible profile near iris owner, not true hidden globe center'}]
def ext(M,y,mode):
 x=np.where((M[y]==0)|((M[y]==64)&(mode=='frontDepth')))[0];assert len(x)
 return {'halfWidth':(x.max()-x.min()+1)/2,'frontDepth':x.min()+.5,'rearCut':x.max()+.5}[mode]
spec=[('upperWidth','halfWidth',0,[158,184,210,236,258]),('lowerWidth','halfWidth',0,[365,386,405,419]),('upperFore','frontDepth',90,[158,184,210,236,258]),('lowerProfile','frontDepth',90,[315,330,339,350,365,380,395,408,419,426]),('rearCut','rearCut',90,[158,184,210,236])]
rows=[]
for name,mode,view,ys in spec:
 C=Camera(T,cam['picture_height_m'],view,0,(480,480))
 for y in ys:
  target=ext(m if view==0 else n,y,mode);Q=section(P,s['F'],T[1]+(240-y-.5)/S);assert len(Q);z=C(Q)[:,0];pred={'halfWidth':(z.max()-z.min())/2,'frontDepth':z.min(),'rearCut':z.max()}[mode]
  normalized=target/W if mode=='halfWidth' else (job['profile'][0][0]-target)/W
  rows.append({'group':name,'mode':mode,'view':view,'row':y,'observedPx':float(target),'baselinePx':float(pred),'signedBaselineMinusObservedPx':float(pred-target),'observedNormalizedW':float(normalized),'sourcePixelQuantizationPx':1,'anatomical':name!='rearCut'})
top=float(np.where(m==0)[0].min()+.5);bt=float(Camera(T,cam['picture_height_m'],0,0,(480,480))(P)[:,1].min())
rows.append({'group':'topCut','mode':'top','view':0,'row':None,'observedPx':top,'baselinePx':bt,'signedBaselineMinusObservedPx':bt-top,'observedNormalizedW':(oy-top)/W,'sourcePixelQuantizationPx':1,'anatomical':False})
d={'originalFitSHA':sha(E/'candidate/Fit.json'),'originalGLBSHA':sha(E/'candidate/Fit.glb'),'actualTrainViewSHAs':{str(v):{x:sha(E/'train'/f'{v}-{x}.png') for x in ['owner','rgb','outer']} for v in [0,90]},'sourceScope':'observed source owner pixels only, explicit native partial visible surface; no complete posterior truth. RearCut target observed open-cut interface, not anatomy. Integrated candidate ear domain excluded from sampled rows by roster. Source source native P/F not read.','gauge':{'target_m':T.tolist(),'pixelsPerM':S,'span':cam['picture_height_m'],'Wpx':W,'Hpx':H,'ox':ox,'oy':oy,'factor':factor,'offset_m':off.tolist()},'semanticMeasurements':semantic,'controlMap':mapped,'rows':rows}
(R/'measurement.json').write_text(json.dumps(d,indent=2))
print('actual measurement rows',len(rows),'semantic',len(semantic),'W/H',W,H,'top',top,bt)

