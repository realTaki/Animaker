"""Read-only qualification; no time-subframe evaluation or candidate build."""
import json,sys,time
from pathlib import Path
import numpy as np
from glb import GLB,S,SOURCE
D=Path(__file__).parent
R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
def select(g,role,rc):
    ai=[i for i,a in enumerate(g.doc['animations'])if a.get('name')==rc['clip']];assert len(ai)==1;ai=ai[0];a=g.doc['animations'][ai]
    assert len(set(c['sampler']for c in a['channels']))==len(a['samplers'])==len(a['channels'])
    seen=set(); rows=[]; grid=None;eligible=[]
    for ci,c in enumerate(a['channels']):
        p=c['target']['path'];node=c['target']['node'];assert (node,p)not in seen;seen.add((node,p))
        si=c['sampler'];sa=a['samplers'][si];t=g.array(sa['input']).ravel();v=g.array(sa['output']);assert t.dtype==v.dtype==np.dtype('<f4')and np.isfinite(t).all()and np.isfinite(v).all()and np.all(np.diff(t)>0)
        variable=bool(np.any(v!=v[0]));geodesicVariable=None;normMin=normMax=dotMin=None
        if p=='rotation':
            u=v.astype(float);n=np.linalg.norm(u,axis=1);u/=n[:,None]
            normMin=float(n.min());normMax=float(n.max());dotMin=float(np.min((u[1:]*u[:-1]).sum(1))) if len(u)>1 else None
            geodesicVariable=bool(np.any(np.abs(u@u[0])<1-1e-12));assert .99999<=normMin<=normMax<=1.00001
            variable=geodesicVariable
        if p in ('rotation','translation') and variable:
            assert sa.get('interpolation','LINEAR')=='LINEAR'and len(t)==len(v)==rc['expectedCount']and len(v[0])==(4 if p=='rotation'else 3)
            if grid is None:grid=t
            else:assert np.array_equal(grid,t)
            eligible.append(si)
        rows.append({'channel':ci,'sampler':si,'targetNode':node,'path':p,'keys':len(t),'interpolation':sa.get('interpolation','LINEAR'),'geodesicVariable':geodesicVariable,'retargetEligible':si in eligible,'nativeQuaternionNormMin':normMin,'nativeQuaternionNormMax':normMax,'consecutiveNativeQuaternionDotMin':dotMin})
    assert eligible and grid is not None and abs(float(grid[0]))<1e-9
    step=np.diff(grid.astype(float));err=float(np.max(np.abs(step/step.mean()-1)));assert err<=.0001
    # Twelve predetermined interval midpoint indices selected only by native grid cardinality.
    k=np.floor((np.arange(12)+.5)*(len(grid)-1)/12).astype(int);held=[float((float(grid[j])+float(grid[j+1]))/2)for j in k]
    assert len(set(held))==12 and not any(x in set(map(float,grid))for x in held)
    return ai,eligible,grid,rows,held,err
if __name__=='__main__':
  cfg=json.load(open(D/'config.json'));result={}
  for role,rs in SOURCE.items():
    assert S(rs['path'])==rs['sha256'];g=GLB(rs['path']);p=PosedGLB(rs['path']);rc=cfg['roles'][role]
    ai,eligible,grid,rows,held,err=select(g,role,rc)
    rest={x.name:x for x in p.parts()};P=np.vstack([x.points for x in rest.values()]);assert np.isfinite(P).all()
    domains=[]
    intervals=rc.get('contactRestCentroidYIntervalsM',{})
    def mask(part):
      y=part.points[part.triangles].mean(1)[:,1]
      return np.ones(len(y),bool) if part.name not in intervals else ((y>=intervals[part.name][0])&(y<=intervals[part.name][1]))
    for a,b in rc['contactPairs']:
        x,y=rest[a],rest[b]
        domains.append({'partA':a,'partB':b,'sourceTrianglesA':len(x.triangles),'sourceTrianglesB':len(y.triangles),'selectedTrianglesA':int(mask(x).sum()),'selectedTrianglesB':int(mask(y).sum()),'selectedSourceFaceIndicesSHA256A':__import__('hashlib').sha256(np.flatnonzero(mask(x)).astype('<i8').tobytes()).hexdigest(),'selectedSourceFaceIndicesSHA256B':__import__('hashlib').sha256(np.flatnonzero(mask(y)).astype('<i8').tobytes()).hexdigest(),'sourceRestBoundsA':[x.points.min(0).tolist(),x.points.max(0).tolist()],'sourceRestBoundsB':[y.points.min(0).tolist(),y.points.max(0).tolist()]})
    e={'actualSourceSHA256':rs['sha256'],'actualSourceFileBytes':g.path.stat().st_size,'clipIndex':ai,'clip':rc['clip'],'actualClipCount':len(g.doc['animations']),'channels':rows,'eligibleSamplerIndices':eligible,'eligibleChannels':len(eligible),'originalKeysPerEligibleChannel':len(grid),'fixedRetainedKeysPerEligibleChannel':(len(grid)+1)//2,'eligibleOriginalNativeKeys':len(grid)*len(eligible),'eligibleRetainedNativeKeys':((len(grid)+1)//2)*len(eligible),'actualDurationSeconds':float(grid[-1]),'actualTimeGridRelativeMaxGapError':err,'heldSubframeTimesSeconds':held,'nativeHoldoutsExactNotSourceKeys':True,'originalRestNativeBoundsM':[P.min(0).tolist(),P.max(0).tolist()],'sourcePartCount':len(rest),'sourceV':len(P),'sourceT':sum(len(x.triangles)for x in rest.values()),'fixedContactDomains':domains}
    result[role]=e;print(role,'count',len(eligible),'keys',len(grid),'duration',grid[-1],'native bounds',e['originalRestNativeBoundsM'],'contact',[(x['partA'],x['partB'],x['sourceTrianglesA'],x['sourceTrianglesB'])for x in domains],flush=True)
  (D/'qualification.json').write_text(json.dumps({'scope':'Actual untouched original source, selected native clip key analysis and rest geometry; no held subframe evaluated and no candidate selected. Source direct original key arrays remain input to both arms.','roles':result},indent=2,allow_nan=False)+'\n')
