from source import *
import time
if __name__=='__main__':
 for n in ('qualification-lock.sha256','source-dependencies.sha256'):
  for l in (D/n).read_text().splitlines():
   h,p=l.split(maxsplit=1);assert S(D/p)==h
 t=time.perf_counter();m,s=source();C=cfg();O=D/'private-source';O.mkdir(exist_ok=False);out={}
 picked=[]
 for c in C['charts']:
  i,v,I=cut(s,c);P=s['P'][v];t0,e,loops,bd=topology(P,I)
  ok=t0['V']==c['sourceExpectedV']and t0['T']==c['sourceExpectedT']and t0['actualBoundaryEdges']==c['sourceExpectedBoundary']and t0['Euler']==1 and t0['actualConnectedComponents']==1 and t0['actualBoundaryDirectedDegree2'] and len(loops)==1 and len(loops[0])==len(bd) and t0['actualNonmanifoldEdges']==t0['actualSameDirectedInteriorEdges']==t0['actualDuplicateFaces']==t0['actualDegenerate3DTriangles']==0
  assert ok
  x=chart_inputs(P,I,loops[0]);inter=x['interior'];ii=x['weightsIndptr'];wg=np.concatenate([x['weightsData'][ii[j]:ii[j+1]]for j in inter]);ww=x['weightsData'];c0=C['sourceQual'];UV=s['raw']['TEXCOORD_0'][v];p=UV.astype(float)[I];A=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]) # actual original placeholder only
  gates={'actualSourceNativeChartDiskTopology':ok,'actualBoundaryArclengthUniqueAndPositive':float(x['boundaryChordUV'].min())>c0['minimumBoundaryNeighborUVChord'],'actualSourceInteriorCountEnough':len(inter)>=c0['minimumInteriorVertices'],'actualGeometryAwareWeightsFiniteStrictPositiveSameGraph':np.isfinite(wg).all()and float(wg.min())>0 and float(np.median(wg))>=c0['minSourceMedianNeighborWeightPositive'],'actualExactChartOriginalFaceAndPhysicalVertexLineage':np.array_equal(v[I],s['F'][i]) and np.array_equal(P,s['P'][v])}
  gates={k:bool(z)for k,z in gates.items()};f=O/f'{c["id"]}.npz'
  np.savez_compressed(f,P=P,I=I,sourceFaceIDs=i,sourceVertexIDs=v,originalUV=UV,originalN=s['raw']['NORMAL'][v],originalC=s['raw']['COLOR_0'][v],**x)
  out[c['id']]={'actualSourceChartTopology':t0,'actualOriginalChartSourceFaceIDsSHA256':digest(i.astype('<i8')),'actualOriginalChartSourceVertexIDsSHA256':digest(v.astype('<i8')),'actualPreservedChartOriginalNativePAndIHash':[digest(P),digest(s['F'][i].astype('<i8'))],'actualBoundaryOrderedOriginalSourceIDSHA256':digest(v[x['loop']].astype('<i8')),'actualBoundaryOriginalPerimeterM':float(x['boundaryLenM'].sum()),'actualBoundaryOriginalMinEdgeM':float(x['boundaryLenM'].min()),'actualCommonBoundaryUVMinAdjacentChord':float(x['boundaryChordUV'].min()),'actualTrueInteriorVertices':len(inter),'actualInteriorDirectedGeometryWeightCount':len(wg),'actualInteriorPositiveGeometryWeightMinMedianMax':[float(wg.min()),float(np.median(wg)),float(wg.max())],'actualOriginalPlaceholderUVOrientationCounts':{'positive':int((A>1e-14).sum()),'negative':int((A<-1e-14).sum()),'nearDegenerate':int((abs(A)<=1e-14).sum())},'actualPrivateChartInputSHA256':S(f),'qualificationGates':gates,'qualified':all(gates.values())}
  picked.append(set(i.tolist()));print(c['id'],out[c['id']],flush=True)
 assert not picked[0]&picked[1]
 # Explicit original full front complementary topology, no UV candidate.
 c={'sourceFaceCentroidZMinimumExclusiveM':-1e-10};# exact front complement source actual original centroids
 P0=s['P'];F0=s['F'];fc=P0[F0].astype(float).mean(1);i=np.flatnonzero(fc[:,2]>=0);v=np.unique(F0[i]);m0=np.full(len(P0),-1,int);m0[v]=np.arange(len(v));front=topology(P0[v],m0[F0[i]])[0];assert front['Euler']==-2 and sorted(front['actualBoundaryLoops'])==[72,72,72,288]
 q={'scope':'Actual source head raw original source disk cuts and input positive weights/boundary arclength only, no parameter solve, candidate UV or export; raw original UV placeholder source context (material untextured). Actual front multiply-connected abstained. Same original source P/I, no shape/morph/rig changes. No held data claim.','actualSourceSHA256':EXPECT,'actualOriginalHeadRawV':len(s['P']),'actualOriginalHeadT':len(s['F']),'actualOriginalUntexturedMaterial':s['material'],'actualActualFrontChartNotDiskAbstention':front,'actualDiskSourceFaceOverlap':len(picked[0]&picked[1]),'roles':out,'qualified':all(x['qualified']for x in out.values()),'actualSourceQualificationWallSeconds':time.perf_counter()-t}
 dump(D/'qualification.json',q);print('qualification',q['qualified'],q['actualSourceQualificationWallSeconds'],S(D/'qualification.json'),flush=True)
