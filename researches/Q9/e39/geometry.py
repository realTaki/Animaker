"""Independent direct native source held-subframe evaluation, stable native triangle IDs."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
from glb import GLB,S,SOURCE
from source_readback import verify
from inspect_source import select
from key_budget import error
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import cross_exact
def mask(q,rc):
    inter=rc.get('contactRestCentroidYIntervalsM',{})
    y=q.points[q.triangles].mean(1)[:,1]
    return np.ones(len(y),bool)if q.name not in inter else ((y>=inter[q.name][0])&(y<=inter[q.name][1]))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def stats(x):
    a=np.asarray(x,float);return {'count':a.size,'mean':float(a.mean()),'RMS':float(np.sqrt(np.mean(a*a))),'P95':float(np.percentile(a,95)),'max':float(a.max())}
def points(p,clip,t):
    z=p.parts(clip=clip,time=t);return z
def world_diff(src,z):
    assert len(src)==len(z)
    out={}
    for a,b in zip(src,z):
        assert a.name==b.name and np.array_equal(a.triangles,b.triangles)and a.points.shape==b.points.shape
        out[a.name]=np.linalg.norm(a.points-b.points,axis=1)*1000
    return out
def delta(a,b,dt):
    return np.vstack([y.points-x.points for x,y in zip(a,b)])*(1000/dt)
def group(role,name):
    n=name.split('/')[0]
    if role=='Willow':
        node=n.lower()
        if any(x in node for x in ('crown','scalp','lock','curl','cowlick','curtain')):return 'hair'
        if any(x in node for x in ('head','mouth','mandibular','auricle','ear','eye','iris','pupil','specular','eyelid','lid fold','eyebrow','nose')):return 'head-optics'
        if any(x in node for x in ('boot','outsole','ankle','instep','bare leg')):return 'legs-footwear'
        if n in ('Shoulders and nape','Hands - articulated fingers'):return 'skin-hands'
        return 'cloth-body'
    if n in ('Hair','Temporal_roots'):return 'hair'
    if n=='Legs':return 'legs-footwear'
    if n=='Torso':return 'skin-hands'
    if n=='Coat':return 'cloth-body'
    if n=='Face'or n.startswith(('Neutral_','Upper_','Lower_','Sclera','Globe','Tapered','Physical','Fine_')):return 'head-optics'
    return 'other-unchanged-geometry'
def control_errors(src,p,clip,t,eligible,q):
    a=src._at_time(clip,t);b=p._at_time(clip,t);rots=[];trans=[]
    for row in q['channels']:
        if not row['retargetEligible']:continue
        key=(row['targetNode'],row['path']);v=error(np.array([a[key]]),np.array([b[key]]),key[1]=='rotation')[0]
        (rots if key[1]=='rotation'else trans).append(v*(180/np.pi if key[1]=='rotation'else 1000))
    return stats(rots),stats(trans)
if __name__=='__main__':
    for l in (D/'prereg.sha256').read_text().splitlines():
        h,p=l.split(maxsplit=1);assert S(D/p)==h
    q=json.load(open(D/'qualification.json'));cfg=json.load(open(D/'config.json'));c=json.load(open(D/'candidate-receipt.json'));assert c['actualPreregSHA256']==S(D/'prereg.sha256')
    O=D/'private-geometry';O.mkdir(exist_ok=False);result={}
    for role,s in SOURCE.items():
        rc=cfg['roles'][role];rq=q['roles'][role];clip=rc['clip'];g=GLB(s['path']);assert S(g.path)==s['sha256']
        P={'Source':PosedGLB(g.path),**{a:PosedGLB(D/'candidates'/f'{role}-{a}.glb')for a in ('A','B')}}
        raw={a:verify(g,GLB(D/'candidates'/f'{role}-{a}.glb'),rq,c['roles'][role][a])for a in ('A','B')}
        rest={z.name:z for z in P['Source'].parts()};masks={z:mask(p,rc)for z,p in rest.items()}
        for row in rq['fixedContactDomains']:
            for part,axis in [(row['partA'],'A'),(row['partB'],'B')]:
                assert digest(np.flatnonzero(masks[part]).astype('<i8'))==row['selectedSourceFaceIndicesSHA256'+axis]
        endpoint=[]
        for t in [0,rq['actualDurationSeconds']]:
            ref=points(P['Source'],clip,t);endpoint.append({a:max(float(x.max())for x in world_diff(ref,points(P[a],clip,t)).values())for a in ('A','B')})
        assert all(v<=1e-9 for d in endpoint for v in d.values())
        grid=P['Source'].clip_keys(clip); # all retained eligible grids were identical; use actual eligible grid for the velocity times.
        _,_,grid,_,held,_=select(g,role,rc);rows=[];collect={a:{'world':[],'vel':[],'parts':{},'groups':{},'rot':[],'trans':[]}for a in ('A','B')}
        for i,t in enumerate(held):
            assert t==rq['heldSubframeTimesSeconds'][i]
            start=time.monotonic();j=np.searchsorted(grid,t)-1;h=(float(grid[j+1])-float(grid[j]))/4
            Z={a:points(p,clip,t)for a,p in P.items()};V={a:delta(points(p,clip,t-h),points(p,clip,t+h),2*h)for a,p in P.items()}
            row={'heldIndex':i,'timeSeconds':t,'velocityHalfIntervalSeconds':h,'arms':{},'contacts':{}}
            for a in ('A','B'):
                dif=world_diff(Z['Source'],Z[a]);E=np.concatenate(list(dif.values()));dv=np.linalg.norm(V[a]-V['Source'],axis=1);rot,trans=control_errors(P['Source'],P[a],clip,t,rq['eligibleSamplerIndices'],rq)
                arr=collect[a];arr['world'].append(E);arr['vel'].append(dv);arr['rot'].append(rot['max']);arr['trans'].append(trans['max'])
                for n,v in dif.items():arr['parts'].setdefault(n,[]).append(v);arr['groups'].setdefault(group(role,n),[]).append(v)
                peak=max(dif,key=lambda n:float(dif[n].max()))
                row['arms'][a]={'worldPositionErrorMm':stats(E),'worldVelocityErrorMmPerSecond':stats(dv),'actualRotationDegrees':rot,'actualTranslationMm':trans,'actualPeakPart':peak,'actualPeakNativeLocalVertexID':int(np.argmax(dif[peak])),'actualPeakErrorMm':float(dif[peak].max())}
            if i in cfg['renderHeldIndices']:
                for a,z in Z.items():
                    f=O/f'{role}-{a}-h{i:02}-world.npy';np.save(f,np.vstack([x.points for x in z]).astype('<f4'))
            if i in cfg['contactHeldIndices']:
                Q={a:{x.name:x for x in z}for a,z in Z.items()}
                for a,b in rc['contactPairs']:
                    pairs={}
                    for arm,m in Q.items():
                        x,y=m[a],m[b];ss=cross_exact(x.points,x.triangles,y.points,y.triangles,selected_a=masks[a],selected_b=masks[b]);pairs[arm]={tuple(map(int,z))for z in ss};np.save(O/f'{role}-h{i:02}-{a.split("/")[0]}-{b.split("/")[0]}-{arm}-faces.npy',ss)
                    row['contacts'][a+' x '+b]={'exactSourcePairCount':len(pairs['Source']),**{arm:{'all':len(pairs[arm]),'newExactSourceStatePairs':len(pairs[arm]-pairs['Source']),'lostSourceStatePairs':len(pairs['Source']-pairs[arm]),'firstNewOriginalFaceIDs':sorted(pairs[arm]-pairs['Source'])[:12]}for arm in ('A','B')}}
            row['evaluationSeconds']=time.monotonic()-start;rows.append(row)
            print(role,i,'mm',[(a,round(v['worldPositionErrorMm']['P95'],6),round(v['actualPeakErrorMm'],6))for a,v in row['arms'].items()],'contact',[(k,v['exactSourcePairCount'],v['A']['newExactSourceStatePairs'],v['B']['newExactSourceStatePairs'])for k,v in row['contacts'].items()], 'sec',row['evaluationSeconds'],flush=True)
        agg={}
        for a,v in collect.items():
            agg[a]={'worldPositionErrorMm':stats(np.concatenate(v['world'])),'worldVelocityErrorMmPerSecond':stats(np.concatenate(v['vel'])),'perPartMm':{n:stats(np.concatenate(x))for n,x in v['parts'].items()},'semanticGroupMm':{n:stats(np.concatenate(x))for n,x in v['groups'].items()},'peakNativeRotationErrorDegrees':float(max(v['rot'])),'peakNativeTranslationErrorMm':float(max(v['trans'])),'newExactSourceStateContactPairOccurrences':sum(c[a]['newExactSourceStatePairs']for r in rows for c in r['contacts'].values()),'lostExactSourceStateContactPairOccurrences':sum(c[a]['lostSourceStatePairs']for r in rows for c in r['contacts'].values())}
        result[role]={'actualIndependentRawReadback':raw,'actualEndpointWholeWorldMaxMm':endpoint,'actualHeldRows':rows,'actualHeldAggregate':agg}
    (D/'geometry-result.json').write_text(json.dumps({'scope':'Direct source native P/I world poses, twelve fixed unseen-between-keys subframes per role; held derivative finite differences around the original interval midpoint. Canonical native parts and stable original triangle IDs, selected contact domains only. Actual authored clip diagnostic, not motion-capture or swept collision guarantee.','actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'roles':result,'actualPrivateWitnessFileSHA256':{f.name:S(f)for f in sorted(O.glob('*.npy'))}},indent=2,allow_nan=False)+'\n')
