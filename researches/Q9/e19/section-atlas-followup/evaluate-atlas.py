"""Actual new held/pose evaluation of source, preserved A/B, C atlas. Historical mode C only, exact old A/B results reused, no previous fits/rerender."""
from pathlib import Path
import sys,json,time,hashlib,collections,math
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');historical='--historical' in sys.argv;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'${ANIMAKE_ORIGINAL_QUALIFICATION_ROOT}');import render
# Use existing prior independent actual evaluator exact point-triangle distance implementation,
# not fitter correspondence code. Fixed true source/candidate area sampling per state.
D14=Path('${ANIMAKE_NATIVE_BEND_STUDY_ROOT}');ns={'__file__':str(D14/'evaluate-recover.py'),'np':np,'math':math}
s=(D14/'evaluate-recover.py').read_text();chunk=s[s.index('def norm_samples'):s.index('def main')];exec(chunk,ns);surface=ns['surface']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads((D/p).read_text())
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
cfg=json.load(open(O/'observation/packet.json'));rig=dict(np.load(O/'observation/rim-rig.npz'));source=np.load(O/'eval-private/true-native-patch.npz');context=np.load(O/'eval-private/true-native-context.npz');mp=np.load(O/'eval-private/context-native-map.npz')
assert sha(D/'C-freeze.sha256')
for s0 in (D/'C-freeze.sha256').read_text().splitlines():
 h,f=s0.split(maxsplit=1);assert sha(D/f.strip())==h
T=time.monotonic();E=D/('evaluation-historical-C' if historical else 'evaluation-new');E.mkdir(exist_ok=False)
states=([('rest',None,0),('raiseHalf','ShoulderRaise_X',.5),('raiseFull','ShoulderRaise_X',1),('adductHalf','ShoulderAdduct_X',.5),('adductFull','ShoulderAdduct_X',1)]if historical else [('rest',None,0),('raise50Half','ShoulderRaise50_X',.5),('raise50Full','ShoulderRaise50_X',1),('adduct42Half','ShoulderAdduct42_X',.5),('adduct42Full','ShoulderAdduct42_X',1)])
cab=load('eval-native-export.json');src=cab
def read(name,a,rc):
 g=PosedGLB(D/(name+'.glb'));p=g.doc['meshes'][0]['primitives'][0];at=p['attributes'];P=g.array(at['POSITION']);F=g.array(p['indices']).reshape(-1,3).astype(int);J=g.array(at['JOINTS_0']).astype(int);we=g.array(at['WEIGHTS_0']);W=np.zeros((len(P),107))
 for j in range(4):np.add.at(W,(np.arange(len(P)),J[:,j]),we[:,j])
 assert np.array_equal(P,(a['P']+rig['origin']).astype('f4'))and np.array_equal(F,a['F'])
 assert np.array_equal(g.array(g.doc['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1),np.linalg.inv(rig['bind']).astype('f4'))
 poses={}
 for state,clip,t in states:
  b=g.parts()[0]if clip is None else g.parts(clip=clip,time=t)[0];assert np.array_equal(b.triangles,F)and np.isfinite(b.points).all();poses[state]=b.points-rig['origin']
 clips={q['name']:[[h['target'],g.array(q['samplers'][h['sampler']]['input']).tolist(),g.array(q['samplers'][h['sampler']]['output']).tolist()]for h in q['channels']]for q in g.doc['animations']}
 n=g.array(at['NORMAL']);u=g.array(at['TEXCOORD_0']);assert np.isfinite(n).all()and np.isfinite(u).all()
 return {'poses':poses,'Praw':P,'F':F,'W':W,'cuff':np.asarray(rc['cuff'],int)[np.argsort(rc['obs_cuff_ids'])],'clips':clips,'native':{'T':len(F),'V':len(P),'actualExactNativeP_I':True,'actualExactSourceBind':True,'actual107Joint':True,'nativeWeightsMaxRowError':float(np.max(abs(W.sum(1)-1))),'finiteNormalsAndUV':True}}
cs=source['P'];CId=mp['originalRawVertexIDs'];CF0=context['F'][mp['originalContextFaceRows']];cf=np.searchsorted(CId,CF0)
truth=read('truth-new',source,src['truth']);C=read('context-new',{'P':context['P'][CId]-rig['origin'],'F':cf},src['contextFinite'])
mods={'source':truth}
if not historical:
 mods.update({'A':read('A-new',np.load(O/'A-radial-geometry.npz'),cab['A']),'B':read('B-new',np.load(O/'B-nonaxis-geometry.npz'),cab['B'])})
mods['C']=read('C-atlas',np.load(D/'C-atlas-geometry.npz'),cab['C'])
assert all(z['clips']==truth['clips']==C['clips']for z in mods.values())
if not historical:assert all(np.array_equal(mods['C']['F'],mods[k]['F'])and np.array_equal(mods['C']['W'],mods[k]['W'])for k in ('A','B'))
if historical:
 for state,_,_ in states:
  oldp=np.load(O/'evaluation'/f'source-{state}-physical.npz');assert np.array_equal(oldp['P'],truth['poses'][state]) and np.array_equal(oldp['F'],truth['F'])
# True exact context source face order and raw-index boundary adjacency, no positional nearest matching.
nativeCu=source['nativeVertexIDs'][np.r_[source['cuff0'],source['cuff1']]];ec={};origC=context['F']
for k,f in enumerate(origC):
 for a,b in zip(f,np.roll(f,-1)):
  if a in nativeCu and b in nativeCu:ec.setdefault(tuple(sorted((int(a),int(b)))),[]).append(k)
rimEdges=[];boundaryContextRows=[]
for i,j in [(0,25),(25,36)]:
 for k in range(i,j):
  n=k+1 if k+1<j else i;rimEdges.append((k,n));a=int(nativeCu[k]);b=int(nativeCu[n]);z=ec[tuple(sorted((a,b)))];assert len(z)==1;boundaryContextRows.append(z[0])
assert len(rimEdges)==36
# Finite context remap native context row -> candidate finite diagnostic row.
lookup={int(v):i for i,v in enumerate(mp['originalContextFaceRows'])};assert all(k in lookup for k in boundaryContextRows)
def geom(P,F):
 t=P[F];cr=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(cr,axis=1);N=cr/np.maximum(area[:,None],1e-30);sq=((t-np.roll(t,-1,axis=1))**2).sum((1,2));quality=2*np.sqrt(3)*area/np.maximum(sq,1e-30)
 edge=collections.defaultdict(list)
 for j,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):edge[tuple(sorted((int(a),int(b))))].append((int(a),int(b),j))
 b={e:v[0]for e,v in edge.items()if len(v)==1};angles=[float(np.degrees(np.arccos(np.clip(N[z[0][2]]@N[z[1][2]],-1,1))))for z in edge.values()if len(z)==2]
 top={'V':len(P),'T':len(F),'Euler':len(P)-len(edge)+len(F),'boundary':len(b),'nonmanifold':sum(len(z)>2 for z in edge.values()),'badWinding':sum(len(z)==2 and z[0][:2]!=z[1][:2][::-1]for z in edge.values()),'degenerate':int((area<1e-12).sum()),'minQuality':float(quality.min()),'minDoubleAreaM2':float(area.min()),'actualLocalInternalEdges':len(angles),'actualInternalP95MaxDeg':[float(np.percentile(angles,95)),max(angles)]}
 return top,N,b,angles
def context_pose(state):
 # Full original rest context P/I exactly; valid posed subset read back from standard native.
 # The invalid remote finger faces are only unknown for poses; for rest use exact original coordinates.
 if state!='rest':return C['poses'][state],C['F'],mp['originalContextFaceIDs'],[lookup[k]for k in boundaryContextRows]
 P0=context['P'].astype('f4').astype(float)-rig['origin'];P0[CId]=C['poses']['rest']
 return P0,context['F'],context['nativeFaceIDs'],boundaryContextRows
def seam(P,F,cu,CP,CF,adj,normal,b):
 cn=render.unit(np.cross(CP[CF[:,1]]-CP[CF[:,0]],CP[CF[:,2]]-CP[CF[:,0]]));angles=[]
 for (i,j),k in zip(rimEdges,adj):
  a,bb=cu[i],cu[j];e=tuple(sorted((int(a),int(bb))));assert e in b;f=b[e][2]
  angles.append(float(np.degrees(np.arccos(np.clip(normal[f]@cn[k],-1,1)))))
 return {'all36ActualSeamAnglesDeg':angles,'p95':float(np.percentile(angles,95)),'max':float(max(angles)),'proximalP95':float(np.percentile(angles[:25],95)),'distalP95':float(np.percentile(angles[25:],95))}
out={'scope':cfg['scope'],'candidateFreezeSHA256':sha(D/'C-freeze.sha256'),'actualCommonOriginalFiniteContextExact':True,'historicalRegressionCOnly':historical,'newDiagnosticPoseRosters':not historical,'nativeSource':{},'states':{}}
for k,v in mods.items():
 out['nativeSource'][k]={**v['native'],'actualCuffRawPDeltaM':float(np.max(abs(v['Praw'][v['cuff']]-truth['Praw'][truth['cuff']]))),'actualCuffNormalizedWDelta':float(np.max(abs(v['W'][v['cuff']]-truth['W'][truth['cuff']]))),'actualNativeCuffPoseDeltaM':{s:float(np.max(np.linalg.norm(v['poses'][s][v['cuff']]-truth['poses'][s][truth['cuff']],axis=1)))for s,_,_ in states}}
span,S=cfg['spanM'],cfg['resolution'];views=cfg['heldViewsNotRendered'] if historical else [[-20,55],[25,-25],[155,-25],[130,20],[175,55]]
def score(a,b):
 e=a&~binary_erosion(a);f=b&~binary_erosion(b)
 return {'IoU':float((a&b).sum()/max((a|b).sum(),1)),'symmetricContourPx':float((distance_transform_edt(~e)[f].mean()+distance_transform_edt(~f)[e].mean())/2)if e.any()and f.any()else None}
for si,(state,_,_) in enumerate(states):
 CP,CF,cids,adj=context_pose(state);rows={};pairids={};images={}
 for k,v in mods.items():
  P=v['poses'][state];F=v['F'];top,N,bd,angles=geom(P,F);se=seam(P,F,v['cuff'],CP,CF,adj,N,bd)
  selfp=exact(P,F,np.ones(len(F),bool));con=cross_exact(P,F,CP,CF)
  # Source context face IDs retained exactly, independent of candidate triangle remapping.
  fp=set(cids[con[:,1]].tolist())if len(con)else set();pairids[k]=fp
  row={'actualTopology':top,'actualSeam':se,'actualStrictSelf':len(selfp),'actualStrictContext':len(con),'nativeContextFaceIDs':sorted(fp),'newContextOriginalFaceIDsVsSource':sorted(fp-pairids['source'])}
  if k!='source':row['trueSurface']=surface(truth['poses'][state],truth['F'],P,F,20261229+si)
  if k in ('B','C') and not historical:row['newContextOriginalFaceIDsVsA']=sorted(fp-pairids['A'])
  np.savez_compressed(E/f'{k}-{state}-physical.npz',P=P,F=F,contextOriginalIDs=cids,selfPairs=selfp,contextPairs=con)
  for j,vw in enumerate(views if state=='rest'else [views[0],views[3]]):
   jointP=np.vstack([P,CP]);jointF=np.vstack([F,CF+len(P)]);_,cl,wi,ids,dep,face=render.render(jointP,jointF,*vw,span,S,owner=np.r_[np.ones(len(F),int),np.zeros(len(CF),int)]);mask=ids==1
   for mode,a0 in [('mask',mask.astype('u1')*255),('context-clay',cl),('context-wire',wi),('patch-clay',np.where(mask,cl,245).astype('u1'))]:Image.fromarray(a0).save(E/f'{k}-{state}-{j}-{mode}.png')
   if k=='source':images[j]=(mask,dep,face,render.unit(np.cross(jointP[jointF[:,1]]-jointP[jointF[:,0]],jointP[jointF[:,2]]-jointP[jointF[:,0]])))
   else:
    ma,z,fi,fn=images[j];cm=binary_erosion(ma&mask,iterations=2);r0=score(ma,mask);pixels=int(cm.sum());r0['commonErodedPixels']=pixels
    if pixels>1000:
     d=(dep[cm]-z[cm])*1000;nm=render.unit(np.cross(jointP[jointF[:,1]]-jointP[jointF[:,0]],jointP[jointF[:,2]]-jointP[jointF[:,0]]));an=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',nm[face[cm]],fn[fi[cm]]),-1,1)));r0.update({'depthRMSMm':float(np.sqrt(np.mean(d*d))),'screenGeomNormalMeanDeg':float(an.mean())})
    else:r0.update({'depthRMSMm':None,'screenGeomNormalMeanDeg':None})
    row.setdefault('views',{})[str(j)]=r0
  rows[k]=row
 out['states'][state]=rows
 print(state,{k:[v['actualStrictSelf'],v['actualStrictContext'],v['actualSeam']['p95'],v.get('trueSurface',{}).get('bidirectional_RMS_mm')]for k,v in rows.items()},flush=True)
aggregate={}
for k in (('C',)if historical else ('A','B','C')):
 rr=[x[k]for x in out['states'].values()];vv=list(rr[0]['views'].values());n=out['nativeSource'][k];s0=[r['source']for r in out['states'].values()];io=[v['IoU']for v in vv];ok=all(v['depthRMSMm'] is not None for v in vv);dep=float(np.mean([x['depthRMSMm']for x in vv]))if ok else None
 g={'all5ExactValidTopology':all(r['actualTopology']['V']==126 and r['actualTopology']['T']==216 and r['actualTopology']['Euler']==0 and r['actualTopology']['boundary']==36 and not any(r['actualTopology'][a]for a in ('nonmanifold','badWinding','degenerate'))for r in rr),'all5AreaQuality':all(r['actualTopology']['minQuality']>=.04 and r['actualTopology']['minDoubleAreaM2']>=1e-8 for r in rr),'actualPoseCuffExact':n['actualCuffRawPDeltaM']==0 and n['actualCuffNormalizedWDelta']<=2e-7 and max(n['actualNativeCuffPoseDeltaM'].values())<=1e-7,'restTrueBidirectionalRMSLE3':rr[0]['trueSurface']['bidirectional_RMS_mm']<=3,'restTrueGeomNormalMeanLE25':rr[0]['trueSurface']['mean_normal_deg']<=25,'actualHeldDepthLE4':ok and dep<=4,'heldMeanIoUGE90':float(np.mean(io))>=.90,'heldAllIoUGE85':min(io)>=.85,'all4MotionTrueRMSLE5':all(r['trueSurface']['bidirectional_RMS_mm']<=5 for r in rr[1:]),'all5PhysicalSeam':all(r['actualSeam']['p95']<=max(25,s['actualSeam']['p95']+10)for r,s in zip(rr,s0)),'all5PhysicalInternalTurn':all(r['actualTopology']['actualInternalP95MaxDeg'][1]<=s['actualTopology']['actualInternalP95MaxDeg'][1]+15 for r,s in zip(rr,s0)),'all5SourceRelativeStrictAndIDs':all(r['actualStrictSelf']<=s['actualStrictSelf']and r['actualStrictContext']<=s['actualStrictContext']and not r['newContextOriginalFaceIDsVsSource']for r,s in zip(rr,s0))}
 aggregate[k]={'gates':g,'passed':sum(g.values()),'total':len(g),'strictPass':all(g.values()),'restBidirectionalRMSMm':rr[0]['trueSurface']['bidirectional_RMS_mm'],'restActualMeanNormalDeg':rr[0]['trueSurface']['mean_normal_deg'],'heldMeanDepthRMSMm':dep,'heldMeanIoU':float(np.mean(io)),'heldMinIoU':min(io),'heldMeanContourPx':float(np.mean([v['symmetricContourPx']for v in vv])),'mean4FlexTrueRMSMm':float(np.mean([x['trueSurface']['bidirectional_RMS_mm']for x in rr[1:]])),'restActualSeamP95':rr[0]['actualSeam']['p95']}
oldr=json.load(open(O/'evaluation/result.json'));assert sha(O/'evaluation/result.json')=='4f5e3e3c5005c880efc921abe265a7361855b9320b5d27b67cdbd22af187c8bb'
comparison={}
for prior in ('A','B'):
 A=(oldr['aggregate'][prior]if historical else aggregate[prior]);B=aggregate['C']
 oldstates=(oldr['states']if historical else out['states'])
 # New primary C vs radial A; B is descriptive comparator. Historical uses preserved earlier A/B scalar/ID receipts.
 g={'heldDepth10PctGain':B['heldMeanDepthRMSMm'] is not None and A['heldMeanDepthRMSMm'] is not None and B['heldMeanDepthRMSMm']<=.9*A['heldMeanDepthRMSMm'],
 'restTrueRMS15PctGain':B['restBidirectionalRMSMm']<=.85*A['restBidirectionalRMSMm'],
 'all5SeamNoMore2DegWorse':all(x['C']['actualSeam']['p95']<=oldstates[s][prior]['actualSeam']['p95']+2 for s,x in out['states'].items()),
 'mean4MotionRMSNonInferiority':B['mean4FlexTrueRMSMm']<=A['mean4FlexTrueRMSMm']+.5,
 'all5StrictContextAndSelfVsPrior':all(x['C']['actualStrictContext']<=oldstates[s][prior]['actualStrictContext'] and x['C']['actualStrictSelf']<=oldstates[s][prior]['actualStrictSelf'] and not(set(x['C']['nativeContextFaceIDs'])-set(oldstates[s][prior]['nativeContextFaceIDs']))for s,x in out['states'].items()),
 'CAbsoluteAllPass':B['strictPass']}
 comparison['C_vs_'+prior]={'gates':g,'passCount':sum(g.values()),'total':len(g),'allPass':all(g.values()),'priorComparatorMetrics':A,'scope':'Historical preserved old scalar/ID evidence'if historical else 'Actual new unseen native views/diagnostic angles; original A/B geometry copies exact'}
out['aggregate']=aggregate;out['comparison']=comparison;out['actualPrimaryMode']='historical C regression not independent'if historical else 'new actual held/pose C vs radial A (B secondary)';out['oldSourceAndABResultsExactSHA256']=sha(O/'evaluation/result.json');out['elapsedSeconds']=time.monotonic()-T;save(E/'result.json',out);print(aggregate,comparison,flush=True)
