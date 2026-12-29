"""Read-only post-result diagnosis: actual frozen geometric edge/pose witnesses and displacement decomposition.
No fitting, new source observations, geometry tuning, or candidate changes.
"""
from pathlib import Path
import numpy as np,json,hashlib,collections
from PIL import Image,ImageDraw,ImageFont
import sys
D=Path(__file__).parent;sys.path.insert(0,'${ANIMAKE_ORIGINAL_QUALIFICATION_ROOT}');import render
E=D/'evaluation';c=np.load(D/'common-chart.npz');P0=c['P'];rad=c['radial'];ix=c['ringOffsets'];g=load=lambda k:np.load(D/(k+'-geometry.npz'));A=g('A-radial');B=g('B-nonaxis');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
F=A['F'];assert np.array_equal(F,B['F']);states=['rest','raiseHalf','raiseFull','adductHalf','adductFull'];names=['source','A','B']
ring=np.searchsorted(ix[1:],np.arange(len(P0)),side='right')
axis=np.array([1.,0.,0.]);tangent=np.cross(np.broadcast_to(axis,rad.shape),rad)
rows={}
for name,X in [('A',A['P']),('B',B['P'])]:
 d=X-P0;actual={'actualWholeRMSDisplacementMm':float(np.sqrt(np.mean((d*d).sum(1)))*1000),'actualMaxDisplacementMm':float(np.linalg.norm(d,axis=1).max()*1000),'rings':[]}
 for k in range(7):
  v=np.flatnonzero(ring==k);d0=d[v];dt=(d0*tangent[v]).sum(1);dr=(d0*rad[v]).sum(1);ax=d0[:,0]
  rec={'ring':k,'nativeV':len(v),'nominalLongitudinalT':k/6,'rmsWorldDeltaMm':float(np.sqrt(np.mean((d0*d0).sum(1)))*1000),'maxAbsAxialMm':float(abs(ax).max()*1000),'maxAbsRadialMm':float(abs(dr).max()*1000),'maxAbsCircumTangentialMm':float(abs(dt).max()*1000),'rmsAxialMm':float(np.sqrt(np.mean(ax*ax))*1000),'rmsRadialMm':float(np.sqrt(np.mean(dr*dr))*1000),'rmsTangentialMm':float(np.sqrt(np.mean(dt*dt))*1000)}
  actual['rings'].append(rec)
 whole=np.linalg.norm(d[25:115],axis=1);near=np.isin(ring,[1,5]);actual['firstAndLastInteriorRingsDisplacementEnergyFraction']=float(np.sum(d[near]**2)/np.sum(d**2))
 actual['firstAndLastInteriorRingsAxialTangentialEnergyFraction']=float((np.sum(d[near,0]**2)+np.sum((d[near]*tangent[near]).sum(1)**2))/max(np.sum(d[:,0]**2)+np.sum((d*tangent).sum(1)**2),1e-20))
 rows[name]=actual
Dg={}
for state in states:
 box={}
 for name in names:
  q=np.load(E/f'{name}-{state}-physical.npz');P=q['P'];F0=q['F'];p=q['selfPairs'];ed=collections.defaultdict(list);cr=np.cross(P[F0[:,1]]-P[F0[:,0]],P[F0[:,2]]-P[F0[:,0]]);area=np.linalg.norm(cr,axis=1);N=cr/np.maximum(area[:,None],1e-30)
  for j,f in enumerate(F0):
   for a,b in zip(f,np.roll(f,-1)):ed[tuple(sorted((int(a),int(b))))].append(j)
  aa=[]
  for edge,z in ed.items():
   if len(z)==2:
    ang=float(np.degrees(np.arccos(np.clip(N[z[0]]@N[z[1]],-1,1))))
    aa.append({'edgeRawIDs':list(edge),'faces':z,'turnDeg':ang,'actualPosedMidpointLocalM':P[list(edge)].mean(0).tolist(),'actualRestMidpointLocalM':np.load(E/f'{name}-rest-physical.npz')['P'][list(edge)].mean(0).tolist(),'actualRings':ring[list(edge)].tolist()if name!='source'else None})
  aa.sort(key=lambda v:-v['turnDeg'])
  pp=P[F0];sq=((pp-np.roll(pp,-1,axis=1))**2).sum((1,2));qu=2*np.sqrt(3)*area/np.maximum(sq,1e-30);j=int(qu.argmin());minq={'faceID':j,'rawIDs':F0[j].tolist(),'nativeRingIDs':ring[F0[j]].tolist()if name!='source'else None,'quality':float(qu[j]),'actualAreaMm2':float(area[j]*.5e6),'actualPosedCenterLocalM':P[F0[j]].mean(0).tolist(),'actualRestCenterLocalM':np.load(E/f'{name}-rest-physical.npz')['P'][F0[j]].mean(0).tolist()}
  pairs=[]
  for i,j in p:
   pp0=np.load(E/f'{name}-rest-physical.npz')['P']
   pairs.append({'actualTrianglePair':[int(i),int(j)],'actualCandidateFaceRings':[ring[F0[i]].tolist(),ring[F0[j]].tolist()]if name!='source'else None,'actualRestFaceCenterLocalM':[pp0[F0[i]].mean(0).tolist(),pp0[F0[j]].mean(0).tolist()],'actualPosedFaceCenterLocalM':[P[F0[i]].mean(0).tolist(),P[F0[j]].mean(0).tolist()]})
  box[name]={'actualWorstEdges':aa[:12],'actualInteriorEdgesOver90':int(sum(x['turnDeg']>90 for x in aa)),'actualMinTriangleQualityWitness':minq,'actualStrictSelfPairWitnesses':pairs}
 Dg[state]=box
out={'candidateFreezeSHA':sha(D/'candidate-freeze.sha256'),'actualEvaluationSHA':sha(E/'result.json'),'actualRadialAxialTangentialDecompositionFromSameRuledPrior':rows,'actualAll5NativeStateWorstEdgesAndCrossings':Dg,'scope':'Post-result direct actual native pose P/F, independently recomputed face normals, exact stored crossing pair IDs. Candidate ring indices 0/6 original cuff, 1/5 immediate interior, 2–4 midband; source actual connectivity different, no false native face pair ID mapping. Rest spatial coordinates relative actual upper arm bind gauged origin. No causal claim based solely on deformation energy or near-depth. No rerender/fit/geometry change.'}
(D/'native-fold-diagnosis.json').write_text(json.dumps(out,indent=2)+'\n')
print('actual ring displacement',json.dumps(rows,indent=1))
for state in ('rest','raiseFull','adductHalf','adductFull'):
 print(state)
 for name in names:
  rr=Dg[state][name];print(name,'max',rr['actualWorstEdges'][0],'min quality',rr['actualMinTriangleQualityWitness'],'self',rr['actualStrictSelfPairWitnesses'][:3])
