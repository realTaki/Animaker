"""Post-gate source diagnostic only. Reproduce rejected utility residuals exactly,
show the actual withheld target projections from training-only numerical fit.
Horizontal-only X/Z fit describes information in the observed projections, never
resurrects a rejected 3D target or authorizes geometry. No native model input."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.optimize import least_squares,linprog
from PIL import Image,ImageDraw,ImageFont
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian,pixel_ray
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
r=json.loads((D/'results/source-result.json').read_text());d=json.loads((D/'observations.json').read_text());assert sha(D/'observations.json')==r['observationSHA'] and sha(D/'solve_observations.py')==r['solverSHA']
fs=d['roster'];train=r['trainTargetFrames'];held=r['heldTargetFrames'];obs={int(k):{a:None if b is None else np.asarray(b,float)for a,b in q.items()}for k,q in d['points'].items()}
mpp=r['conditionalMPerFrontPx'];origin=np.asarray(r['eyeOriginConditionalM']);inter=r['frontInterocularConditionalM']
labels=[k for k,v in d['labels'].items()if v['kind']=='target']
def cams(q):
 out={}
 for f,yaw,s in zip(fs,q['yaw_deg'],q['relative_scale']):
  ppm=s/mpp;C=Camera(origin,1280/ppm,yaw=yaw,size=(1280,720));px,py=obs[f]['near_pupil'];C.target=origin-C.axes[0]*(px-360)/ppm+C.axes[1]*(py-640)/ppm;out[f]=C
 return out
def full_rejected_numerical(k,C,q):
 # Exact utility math reproduced from same source, not a second gate or a new model.
 sigma=np.hypot(d['labels'][k]['sigma_px'],d['labels']['near_pupil']['sigma_px'])
 A=[];b=[]
 for f in train:
  o,v=pixel_ray(C[f],obs[f][k]);s=C[f].size[0]/C[f].span
  H=(np.eye(3)-np.outer(v,v))*s/sigma;A.append(H);b.append(H@o)
 x0=np.linalg.lstsq(np.vstack(A),np.concatenate(b),rcond=None)[0]
 def calc(x):
  ee=[];jj=[]
  for f in train:
   p,j,_=projection_jacobian(C[f],x);ee.extend((p-obs[f][k])/sigma);jj.extend(j/sigma)
  return np.array(ee),np.array(jj)
 fit=least_squares(lambda x:calc(x)[0],x0,jac=lambda x:calc(x)[1],loss='soft_l1',f_scale=2,max_nfev=40);assert fit.success
 proj=[]
 for f in fs:
  p=projection_jacobian(C[f],fit.x)[0];e=p-obs[f][k];proj.append({'frame':f,'split':'held'if f in held else'train','observedXY':obs[f][k].tolist(),'rejectedSharedPointProjectedXY':p.tolist(),'residualXYpx':e.tolist(),'distancePx':float(np.linalg.norm(e))})
 # Original rejected public gate intentionally withheld XYZ; this display-only numerical replay
 # must match every original reported training residual exactly, never publish as usable xyz.
 old={int(v['view_id']):v for v in q['triangulation']['rows']if'residual_xy_px'in v}
 err=max(float(np.max(np.abs(np.asarray(v['residualXYpx'])-old[v['frame']]['residual_xy_px'])))for v in proj if v['frame']in train)
 assert err<1e-7,err
 return {'scope':'display-only actual training diagnostic replay of rejected estimate; XYZ intentionally not exposed as modeling control','trainResidualParityMaxPx':err,'rows':proj,'heldDistancePx':[v['distancePx']for v in proj if v['frame']in held],'trainHorizontalRMSPx':float(np.sqrt(np.mean([v['residualXYpx'][0]**2 for v in proj if v['frame']in train]))),'trainVerticalRMSPx':float(np.sqrt(np.mean([v['residualXYpx'][1]**2 for v in proj if v['frame']in train])))}
def horizontal(k,C,cam):
 sig=np.hypot(d['labels'][k]['sigma_px'],d['labels']['near_pupil']['sigma_px'])
 A=[];b=[]
 for f in train:
  p,J,_=projection_jacobian(C[f],np.zeros(3));A.append(J[0,[0,2]]);b.append(obs[f][k][0]-p[0])
 A=np.array(A);b=np.array(b);seed=np.linalg.lstsq(A,b,rcond=None)[0];fit=least_squares(lambda x:(A@x-b)/sig,seed,jac=lambda x:A/sig,loss='soft_l1',f_scale=2,max_nfev=40)
 assert fit.success;v=fit.x;e=A@v-b
 rows=[]
 for f in fs:
  y=obs[f][k][1];px,J,_=projection_jacobian(C[f],np.zeros(3));pred=float(px[0]+J[0,[0,2]]@v);vert=(y-obs[f]['near_pupil'][1])/cam['relative_scale'][fs.index(f)]
  rows.append({'frame':f,'split':'held'if f in held else'source-train','observedX':float(obs[f][k][0]),'diagnosticProjectedX':pred,'horizontalResidualPx':pred-float(obs[f][k][0]),'faceRegisteredVerticalOffsetFrontPx':float(vert)})
 lhs=np.vstack([A,-A]);rhs=np.r_[b+8,-b+8];box=[]
 for q in np.eye(2):
  lo=linprog(q,A_ub=lhs,b_ub=rhs,bounds=[(None,None)]*2,method='highs');hi=linprog(-q,A_ub=lhs,b_ub=rhs,bounds=[(None,None)]*2,method='highs')
  if not lo.success or not hi.success:box=None;break
  box.append([float(lo.fun),float(-hi.fun)])
 return {'scope':'descriptive horizontal-only source X/Z observation with same frozen cameras, no vertical fit or accepted point','rank':int(np.linalg.matrix_rank(A)),'condition':float(np.linalg.cond(A)),'trainRMSPx':float(np.sqrt(np.mean(e**2))),'trainMaxPx':float(np.max(abs(e))),'heldAbsPx':[abs(x['horizontalResidualPx'])for x in rows if x['frame']in held],'conditionalXZinChosenRoleGaugeM':v.tolist(),'eyeRelativeXZinInterocularUnits':((v-origin[[0,2]])/inter).tolist(),'conditional8pxHorizontalBoxXZ_M':box,'rows':rows}
q=r['nominal'];C=cams(q['camera'])
ans={};variants=[q]+r['cameraSensitivity']
for k in labels:
 f=full_rejected_numerical(k,C,q['target'][k]);h=horizontal(k,C,q['camera']);v=[x['faceRegisteredVerticalOffsetFrontPx']for x in h['rows']]
 hs=[]
 for a in variants:
  cc=cams(a['camera']);z=horizontal(k,cc,a['camera'])
  hs.append({'cameraOmitted':a['camera'].get('omitted'),'initialization':a['camera']['variant'],'cameraGate':a['camera']['cameraGate'],'earGate':a['independentEar']['heldGate'],'horizontalRMS':z['trainRMSPx'],'heldAbsPx':z['heldAbsPx'],'xz':z['conditionalXZinChosenRoleGaugeM'],'box':z['conditional8pxHorizontalBoxXZ_M']})
 bs=[np.array(x['box'])for x in hs if x['box']is not None and x['cameraGate']and x['earGate']]
 union=None;expanded=None
 if bs:
  u=np.stack(bs);union=np.c_[u[:,:,0].min(0),u[:,:,1].max(0)];ee=[]
  for sc in [.95,1.05]:
   for zz in [-.010,.010]:
    rr=origin[[0,2],None]+sc*(union-origin[[0,2],None]);rr[1]+=zz;ee.append(rr)
  e=np.stack(ee);expanded=np.c_[e[:,:,0].min(0),e[:,:,1].max(0)]
 ans[k]={'rejected3DDisplayOnly':f,'horizontalOnlyPostGateDiagnostic':h,'faceRegisteredVerticalOffsetRangeFrontPx':[float(min(v)),float(max(v))],'faceRegisteredVerticalOffsetSpanFrontPx':float(max(v)-min(v)),'horizontalCameraSensitivity':hs,'horizontalQualifiedCameraVariantUnionXZ_M':None if union is None else union.tolist(),'assumedGaugeExpandedHorizontalUnionXZ_M':None if expanded is None else expanded.tolist(),'geometryControlQualified':False}
# Annotated real source board, face markers and two actual terminal observations. No new model.
font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',20)
small=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',15)
cols=4;pw=410;ph=453;board=Image.new('RGB',(cols*pw,2*ph+88),'#eef1f4');dd=ImageDraw.Draw(board)
dd.text((10,9),'Pilot source-only face camera qualifies; two real long temple terminals fail fixed 3D consistency',font=font,fill='#233344')
dd.text((10,37),'Red face: observed / green face: source-only projection; red & purple: actual main/fine tip; orange: rejected 3D projection; cyan stroke: horizontal-only X at observed Y',font=small,fill='#233344')
dd.text((10,58),'No native geometry in camera or target fit. Held f45 & f75 target-only; horizontal diagnostic is not a 3D modeling control.',font=small,fill='#233344')
# Camera shared relative shape belongs to front eye anchor gauge.
shape=q['camera']['shapeRelativeFrontPixels'];shapeWorld={k:origin+mpp*np.asarray(v)for k,v in shape.items()}
for i,f in enumerate(fs):
 x=(i%cols)*pw;y=88+(i//cols)*ph;img=Image.open(D/f'source/frame{f}.png').convert('RGB')
 face=img.crop((0,380,720,740)).resize((396,198),Image.Resampling.LANCZOS);tip=img.crop((0,800,720,1160)).resize((396,198),Image.Resampling.LANCZOS)
 dr=ImageDraw.Draw(face);dt=ImageDraw.Draw(tip)
 def xy(p,crop):return (p[0]*.55,(p[1]-crop)*.55)
 def cross(draw,p,color,n=4):u,v=p;draw.line((u-n,v,u+n,v),fill=color,width=2);draw.line((u,v-n,u,v+n),fill=color,width=2)
 for k,v in obs[f].items():
  if v is None or k in labels:continue
  a=xy(v,380);dr.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline='#ff4d4d',width=2)
  if k in shapeWorld:cross(dr,xy(projection_jacobian(C[f],shapeWorld[k])[0],380),'#16b760')
 for k,color in zip(labels,['#f73339','#963cf1']):
  a=next(v for v in ans[k]['rejected3DDisplayOnly']['rows']if v['frame']==f);h=next(v for v in ans[k]['horizontalOnlyPostGateDiagnostic']['rows']if v['frame']==f)
  p=xy(a['observedXY'],800);q0=xy(a['rejectedSharedPointProjectedXY'],800);h1=xy([h['diagnosticProjectedX'],a['observedXY'][1]],800)
  dt.ellipse((p[0]-4,p[1]-4,p[0]+4,p[1]+4),outline=color,width=3);cross(dt,q0,'#ff9518',5);dt.line((h1[0],p[1]-9,h1[0],p[1]+9),fill='#16c5d7',width=2)
 # annotate real actual yaws and rejected diagnostics
 yy=q['camera']['yaw_deg'][i];dd.text((x+4,y+2),f'f{f} | yaw {yy:+.1f}° | '+('TARGET HOLD'if f in held else'TARGET TRAIN'),font=small,fill='#233344')
 board.paste(face,(x+5,y+22));board.paste(tip,(x+5,y+222))
 v=[next(v['distancePx']for v in ans[k]['rejected3DDisplayOnly']['rows']if v['frame']==f)for k in labels]
 h=[abs(next(v['horizontalResidualPx']for v in ans[k]['horizontalOnlyPostGateDiagnostic']['rows']if v['frame']==f))for k in labels]
 dd.text((x+6,y+423),f'Rejected 3D {v[0]:.1f}/{v[1]:.1f}px | X only {h[0]:.1f}/{h[1]:.1f}px',font=small,fill='#233344')
board.save(D/'results/actual-pilot-source-terminal-diagnosis.jpg',quality=94)
output={'sourceResultSHA':sha(D/'results/source-result.json'),'observationsSHA':sha(D/'observations.json'),'sourceBoardSHA':sha(D/'results/actual-pilot-source-terminal-diagnosis.jpg'),'actualIndependentRegisteredCameraVariants':sum(x['camera']['cameraGate']and x['independentEar']['heldGate']for x in variants),'totalCameraVariants':len(variants),'targets':ans,'finalDisposition':'ABSTAIN on full 3D terminal/curve fit; no candidate or geometry modification. Horizontal-only evidence explicitly post-gate descriptive, source scale/origin uncertain and source hair length differs from role body film.'}
(D/'results/source-terminal-diagnostic.json').write_text(json.dumps(output,indent=2)+'\n')
print('camera variants',output['actualIndependentRegisteredCameraVariants'],'/',len(variants))
for k,p in ans.items():
 a=p['rejected3DDisplayOnly'];h=p['horizontalOnlyPostGateDiagnostic'];print(k,'full train xy RMS',a['trainHorizontalRMSPx'],a['trainVerticalRMSPx'],'held',a['heldDistancePx'],'Xonly',h['trainRMSPx'],h['heldAbsPx'],'vert span',p['faceRegisteredVerticalOffsetSpanFrontPx'],'horizontal union',p['horizontalQualifiedCameraVariantUnionXZ_M'],'expanded',p['assumedGaugeExpandedHorizontalUnionXZ_M'])
print('board',output['sourceBoardSHA'])
