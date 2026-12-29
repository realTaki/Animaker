"""Actual role-local source-guide preflight only. No native geometry edits/exports.
Named semantic terminal + iris gauge + true native ray support over exact sampled poses."""
from pathlib import Path
import sys,json,hashlib,collections,time
import numpy as np
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R))
from base.qa.render_views import Camera
from base.qa.posed_glb import PosedGLB,join
from base.fit.calibrated_measurements import projection_jacobian
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
O=Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK']);src=O/'stage/pilot-motion.glb';assert sha(src)=='2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9'
A=Path(__import__('os').environ['ANIMAKE_PILOT_Q1_SOURCE_WORK'])
r=json.loads((A/'source-result.json').read_text());h=json.loads((A/'source-terminal-diagnostic.json').read_text());tq=json.loads((D/'prospective/results/fresh-horizontal-qualification.json').read_text());assert sha(D/'prospective/results/fresh-horizontal-qualification.json')=='ec07fc318cb3be709d9d0bdca75e1007c14bbf45a07621856169f9cf8e980ffb'and tq['nominal']['targets']['near_temple_main_terminal']['partialXGate']
fq=json.loads((D/'prospective/results/face-qualification-frozen.json').read_text());assert fq['qualifiedMinimum3'] and set(fq['cameraNominal']['qualifiedFrames'])=={26,41,57,72}
g=PosedGLB(src);parts=g.parts();by={p.name:p for p in parts};name='Hair.TempleCurtain.R/0';p=by[name];node,_,_,pr=next(x for x in g.surfaces()if x[2]==name);att=pr['attributes'];P=g.array(att['POSITION']).astype(float);F=p.triangles;UV=g.array(att['TEXCOORD_0']);T=1-UV[:,1].astype(float);target=int(np.argmax(T));assert T[target]==1 and int(np.sum(T==1))==1
guide=json.loads((O/'stage/hair-guides-v3.json').read_text());piece=next(q for q in guide['pieces']if q['name']=='Hair.TempleCurtain.R');lf=np.array(guide['rails'][piece['left']][-1][1]);rt=np.array(guide['rails'][piece['right']][-1][1]);assert np.array_equal(lf,rt) and np.max(abs(lf-P[target]))<1e-7
def centroid(p):
 q=p.points[p.triangles];A=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);return (q.mean(1)*A[:,None]).sum(0)/A.sum()
near=by['Optic.R · blue iris/0'];far=by['Optic.L · blue iris/0'];nr=centroid(near);fr=centroid(far);iod=fr[0]-nr[0];o=np.asarray(r['eyeOriginConditionalM']);si=r['frontInterocularConditionalM'];scale=si/iod
# True selected native terminal and source prior normalized horizontal measurement.
k='near_temple_main_terminal';q=h['targets'][k];x=np.asarray(q['horizontalOnlyPostGateDiagnostic']['conditionalXZinChosenRoleGaugeM']);bound=np.asarray(q['horizontalQualifiedCameraVariantUnionXZ_M']);rel=(x-o[[0,2]])/si;relativeBox=(bound-o[[0,2],None])/si
nom=nr[[0,2]]+iod*rel;nativeBox=nr[[0,2],None]+iod*relativeBox
allBoxes=[]
for a in [.95,1.05]:
 for xx in [nr[0]-.003,nr[0]+.003]:
  for z in [near.points[:,2].min(),near.points[:,2].max()]:
   allBoxes.append(np.array([xx,z])[:,None]+a*iod*relativeBox)
B=np.stack(allBoxes);expanded=np.c_[B[:,:,0].min(0),B[:,:,1].max(0)]
p0=P[target];x_ok=bool(expanded[0,0]<=p0[0]<=expanded[0,1]);posterior=bool(p0[2]>expanded[1,1]);print('source gauge',nr,iod,nom,expanded,'native',p0,'X ok',x_ok,'posterior robust',posterior,flush=True)
assert x_ok and posterior
def gate(t):
 s=np.clip((t-.90)/.10,0,1);return s**3*(10-15*s+6*s*s)
G=gate(T);changed=G>0
# No shared exact lower source rail with unrelated visible native parts.
keys={a.tobytes()for a in P[changed].astype(np.float32)};shared=[]
for _,_,nm,pp in g.surfaces():
 if nm==name:continue
 a=g.array(pp['attributes']['POSITION']);m=sum(v.tobytes()in keys for v in a.astype(np.float32))
 if m:shared.append([nm,m])
assert not shared,shared
# Actual source positions of all 14 physical pointed hair leaves, role semantic inventory.
inventory=[]
for part in parts:
 if not part.name.startswith('Hair.'):continue
 v=np.flatnonzero(np.isclose(part.points[:,1],part.points[:,1].min(),atol=1e-7));inventory.append({'name':part.name,'T':len(part.triangles),'uniqueBottomVertexCount':len(v),'actualTerminalM':part.points[v].tolist()})
# Existing posed actual same source weights and direction field. Ear/head, body/garment,
# glove, optics and other hair all actual native host; no weapon/technical prop branch.
sk=g.doc['skins'][0];ib=g.array(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);jj=g.array(att['JOINTS_0']).astype(int);ww=g.array(att['WEIGHTS_0']).astype(float)
states=[('Rest',None,0),('HeadTurn0.5','HeadTurn',.5),('HeadTurn1.5','HeadTurn',1.5),('Motion0.5','NativeMotionStress',.5),('Motion1.5','NativeMotionStress',1.5)]
bary=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
sel=G[F].max(1)>0;ff=F[sel];limit=.016;margin=.0015;alllimits=[];rows=[]
def firsthit(o,d,tri):
 # Actual finite swept support sample along native posed linear displacement per metre of rest amplitude.
 end=o+d*(limit+.006);lo=np.minimum(o,end)-1e-7;hi=np.maximum(o,end)+1e-7
 ok=(tri.max(1)>=lo).all(1)&(tri.min(1)<=hi).all(1)
 tri=tri[ok]
 if not len(tri):return np.inf
 a=tri[:,0];e1=tri[:,1]-a;e2=tri[:,2]-a;q=o-a
 h=np.cross(d,e2);det=np.einsum('ij,ij->i',e1,h)
 good=abs(det)>1e-14;inv=np.divide(1.,det,out=np.zeros_like(det),where=good)
 u=np.einsum('ij,ij->i',q,h)*inv;w=np.cross(q,e1);v=(w@d)*inv;t=np.einsum('ij,ij->i',e2,w)*inv
 good&=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>=0)&(t<=limit+.006)
 return float(t[good].min())if good.any()else np.inf
for label,clip,ti in states:
 pos=parts if clip is None else g.parts(clip=clip,time=ti);pa=next(a for a in pos if a.name==name);host=[a for a in pos if a.name!=name]
 hp,hf,ow=join(host);tri=hp[hf]
 world=g.world(moved=g._at_time(clip,ti)if clip else None)
 move=np.array([world[j]for j in sk['joints']])@ib;M=np.einsum('vj,vjab->vab',ww/ww.sum(1,keepdims=True),move[jj])
 disp=-G[:,None]*M[:,:3,2]
 pts=np.einsum('ki,tij->tkj',bary,pa.points[ff]).reshape(-1,3);ds=np.einsum('ki,tij->tkj',bary,disp[ff]).reshape(-1,3)
 norm=np.linalg.norm(ds,axis=1);valid=norm>1e-8;pts=pts[valid];ds=ds[valid];norm=norm[valid]
 # Restrict native host triangles by global actual sample swept bound, not hide visible host parts.
 lows=np.minimum(pts,pts+ds*(limit+.006)).min(0);highs=np.maximum(pts,pts+ds*(limit+.006)).max(0);keep=(tri.max(1)>=lows).all(1)&(tri.min(1)<=highs).all(1);tr=tri[keep]
 lim=[];hits=[]
 for pt,dv,n in zip(pts,ds,norm):
  hit=firsthit(pt,dv,tr)
  if np.isfinite(hit):
   hits.append(hit);lim.append(max(0.,hit-margin/n))
 a=min(lim,default=limit);alllimits.append(a);rows.append({'state':label,'actualBarycentricSamples':len(pts),'candidateHostTriangles':len(tr),'positiveRayHitCountWithin22mmAmplitude':len(hits),'minHitAmplitudeM':min(hits,default=None),'conservativeAllowedAmplitudeM':min(a,limit)})
 print(label,len(pts),len(tr),len(hits),a,flush=True)
rayMax=min(limit,*alllimits)
# Original source actual rail indices resolve direct native model P, no new mesh output.
hair=json.loads((O/'stage/hair-v3.json').read_text());mesh=next(a for a in hair['meshes']if a['name']=='Hair.TempleCurtain.R')
assert np.max(abs(np.asarray(mesh['P'])-P))<1e-7 and np.array_equal(np.asarray(mesh['I']),F)
assert len(piece['stations'])==17 and piece['stations'][-3:]==[.9,.96,1.0]
li=np.asarray(mesh['metadata']['railIndices']['left']);ri=np.asarray(mesh['metadata']['railIndices']['right'])
assert np.max(abs(T[li]-np.asarray(piece['stations'])))<1e-7 and np.max(abs(T[ri]-np.asarray(piece['stations'])))<1e-7
assert len(set([int(li[-2]),int(ri[-2])]))==2 and li[-1]==ri[-1]==target
# Every turn from actual source pair edges and center, no artistic label by angle alone.
def turns(v):
 e=np.diff(v,axis=0);e=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-20)
 return np.degrees(np.arccos(np.clip(np.sum(e[:-1]*e[1:],axis=1),-1,1)))
origCurves={'left':P[li],'right':P[ri],'center':(P[li]+P[ri])*.5}
baseTurns={k:turns(v) for k,v in origCurves.items()}
def turn_check(A):
 curves={'left':P[li]-np.c_[np.zeros(len(li)),np.zeros(len(li)),A*G[li]],'right':P[ri]-np.c_[np.zeros(len(ri)),np.zeros(len(ri)),A*G[ri]]}
 curves['center']=(curves['left']+curves['right'])*.5
 rows={};ok=True
 for k,v in curves.items():
  n=turns(v);old=baseTurns[k];diff=n-old
  # Only adjacent turns touching moved terminal rows; unchanged prefix appears exact.
  use=np.flatnonzero(np.abs(diff)>1e-8)
  valid=bool((diff<=8+1e-8).all() and all(n[i]<=max(45.,old[i])+1e-8 for i in use))
  rows[k]={'maxAddedTurnDeg':float(max(0.,diff.max())),'maxAffectedTurnDeg':float(n[use].max())if len(use)else 0.,'affectedStationTurns':[[float(piece['stations'][i+1]),float(old[i]),float(n[i])]for i in use],'guard':valid}
  ok &= valid
 return ok,rows
continuum=[]
for a in np.arange(0.,limit+.00001,.00025):
 ok,turn=turn_check(float(a));continuum.append({'amplitudeM':float(a),'withinRaySupport':bool(a<=rayMax+1e-12),'trueRailTangentGuard':bool(ok),'maxAddedTurnDeg':max(v['maxAddedTurnDeg']for v in turn.values())})
vi=[z['amplitudeM'] for z in continuum if z['withinRaySupport'] and z['trueRailTangentGuard']]
amplitude=max(vi,default=0.);safe=bool(amplitude>=.008)
turnExact=turn_check(amplitude)[1]
print('terminal support ray max',rayMax,'curvature-selected',amplitude,turnExact,flush=True)
# Descriptive actual source projection X baseline, conditional source eye-gauge mapping.
nativeXZ=o[[0,2]]+scale*(p0[[0,2]]-nr[[0,2]])
sourceRows=[]
for c in fq['cameraNominal']['freshRows']:
 if not c['cameraGate']:continue
 z=c['camera'];C=Camera(z['target_m'],z['picture_height_m'],yaw=z['yaw_deg'],pitch=z['pitch_deg'],size=(z['pixels'][1],z['pixels'][0]));v=next(x['targets'][k]for x in tq['nominal']['rows']if x['frame']==c['frame']);obs=np.asarray(v['sourceXY']);oldx=float(projection_jacobian(C,np.array([nativeXZ[0],o[1],nativeXZ[1]]))[0][0]);planX=float(projection_jacobian(C,np.array([nativeXZ[0],o[1],nativeXZ[1]-scale*amplitude]))[0][0])
 sourceRows.append({'frame':c['frame'],'actualObservedX':float(obs[0]),'actualNativeProjectedX':oldx,'analyticalPartialExpectedX':planX,'beforeError':oldx-obs[0],'plannedError':planX-obs[0]})
before=float(np.sqrt(np.mean([v['beforeError']**2 for v in sourceRows])));after=float(np.sqrt(np.mean([v['plannedError']**2 for v in sourceRows])));gain=(before-after)/before
out={'scope':'No geometry edit or export. Predeclared source qualification, exact actual native named terminal and conditional eye registration, bounded sampled host ray support only. Fine target absent, Y preserved prior. Source candidate fresh errors analytic projection only before actual export.','frozenMotionSHA':sha(src),'sourceGuideSHA':sha(O/'stage/hair-guides-v3.json'),'prospectiveHorizontalQualificationSHA':sha(D/'prospective/results/fresh-horizontal-qualification.json'),'roleProtocolSHA':sha(D/'terminal-only-protocol.md'),'nativeIrisNearAreaCentroidM':nr.tolist(),'nativeIrisFarAreaCentroidM':fr.tolist(),'actualNativeIrisDepthRangeM':[float(near.points[:,2].min()),float(near.points[:,2].max())],'nativeInterocularM':float(iod),'sourceInterocularM':si,'nativeToSourceScale':float(scale),'sourceXZRoleGaugeNominalM':nom.tolist(),'conditionalSourceXZRoleGaugeBoxM':nativeBox.tolist(),'expandedNativeGaugeXZBoxM':expanded.tolist(),'nativeTerminalM':p0.tolist(),'nativeTerminalV':target,'actualNativeSourceRailTerminalBothExact':True,'nativeHairInventory':inventory,'fineCompanionPresent':False,'XAlreadyWithinGaugeUncertainty':x_ok,'ZPosteriorDirectionRobust':posterior,'changedOnlyProposedLastSectionVertices':int(changed.sum()),'actualLowerSharedExternalPositions':shared,'supportStates':rows,'sampledSafePosteriorAmplitudeM':float(amplitude),'minimum8mmTravel':safe,'raySupportAmplitudeM':float(rayMax),'actualNativeRailTangentTurns':turnExact,'physicalCurvatureContinuum':continuum,'frontXExactPlan':True,'nativeYExactPlan':True,'freshPreflightRows':sourceRows,'actualNativeXBaselineRMSPx':before,'prospectiveAnalyticalXAfterRMSPx':after,'expectedGain':gain,'editPreflightQualified':bool(safe and all(abs(v['plannedError'])<abs(v['beforeError'])for v in sourceRows)),'bound':'16mm cap / 1.5mm true sample-ray safety margin; not a continuous surface or swept collision certificate'}
(D/'results/native-terminal-preflight.json').write_text(json.dumps(out,indent=2)+'\n')
print('QUALIFIED?',out['editPreflightQualified'],'amplitude',amplitude,'old/new RMS',before,after,'gain',gain,flush=True)
