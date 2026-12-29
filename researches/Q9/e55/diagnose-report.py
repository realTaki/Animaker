"""Reporting only, already observed fixed development native poses, no new pose or A/B."""
from source import *
q=json.load(open(D/'qualification.json'));assert not q['actualSourceQualificationPass']
c=cfg();g,p,z=source();groups,sg=all_groups(z);bad=[x for x in groups if len({sg[i]for i in x})>1];assert len(bad)==16
rows=[];maxerr=0
for ca in c['developmentPoses']:
 moved=p._at_time(ca['clip'],ca['time'])if ca['clip']else{}
 world=p.world(moved=moved);M={j:world[j]@z['ib'][i].T for i,j in enumerate(z['boneNodes'])};v=native(p,z,ca);r=[]
 for a,x in zip(bad,q['actualDifferentGroupRows']):
    ss=[pair_norm(sg[i])for i in a];allj=sorted(set().union(*ss));w=np.array([[s.get(j,0)for j in allj]for s in ss]);var=np.ptp(w,axis=0)>0
    pos=np.r_[z['P'][a[0]].astype(float),1.]
    y=np.asarray([(M[j]@pos)[:3]for j in allj]);pred=w@y;error=float(np.max(np.linalg.norm(pred-v[list(a)],axis=1))*1000);maxerr=max(error,maxerr)
    spread=max([float(np.linalg.norm(y[i]-y[j])*1000)for i,j in combinations(np.flatnonzero(var),2)]or[0.])
    db=max([float(np.linalg.norm(M[allj[i]][:3,:3]-M[allj[j]][:3,:3]))for i,j in combinations(np.flatnonzero(var),2)]or[0.])
    r.append({'actualOriginalSourceRepresentativeRawVertexID':a[0],'actualVariedGlobalJointNames':[p.nodes[j].get('name')for j,d in zip(allj,var)if d],'actualSourceRestPointTransformResultSpreadAmongVariedJointsMm':spread,'actualVariedGlobalJointEffectiveAffineLinearMaxFrobeniusDelta':db,'actualOriginalNativeGroupGapMm':gap(v,a),'actualIndependentRationalBlendedNativePMaxErrorMm':error,'actualLargeNormalizedWeightDeltaGroupDescriptive':x['actualMaxPositiveWeightDelta']>=.001})
 rows.append({'actualSourceDevPose':ca,'actualRows':r,'actualLargeWeightDifferenceGroupCount':sum(a['actualLargeNormalizedWeightDeltaGroupDescriptive']for a in r),'actualLargeWeightDifferenceGroupMaxLocalJointTransformSpreadMm':max(x['actualSourceRestPointTransformResultSpreadAmongVariedJointsMm']for x in r if x['actualLargeNormalizedWeightDeltaGroupDescriptive']),'actualLargeWeightDifferenceGroupMaxSourceGapMm':max(x['actualOriginalNativeGroupGapMm']for x in r if x['actualLargeNormalizedWeightDeltaGroupDescriptive'])})
assert maxerr<1e-5,maxerr
o={'scope':'Descriptive independent source transform arithmetic on exact three already observed dev states, no new pose/source/candidate/contact comparison. Original actual per-group global joint transform M_j = actual world × actual source inverse bind, same rest point. Exact rational aggregated normalized source weights reproduce original source posed raw P. Large weight deviation threshold .001 solely for transparent diagnostic grouping. Similar effective joint transforms in tested states explain near-coincident behavior, not general fixed joint equivalence or seam identity.','actualSourceQualificationSHA256':S(D/'qualification.json'),'actualMaxIndependentNativePRecomputeDiffMm':maxerr,'actualDevRows':rows}
(D/'joint-diagnosis.json').write_text(json.dumps(o,indent=2)+'\n')
print('source direct recompute error mm',maxerr)
for x in rows:print(x['actualSourceDevPose']['id'],x['actualLargeWeightDifferenceGroupCount'],x['actualLargeWeightDifferenceGroupMaxLocalJointTransformSpreadMm'],x['actualLargeWeightDifferenceGroupMaxSourceGapMm'])
