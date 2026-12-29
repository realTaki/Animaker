"""Independent actual native held geometry/contact evaluation using stable wall-cell/rim identities."""
from source import *
from source_readback import verify
from strict_crossing_gate import exact,cross_exact
import time
def loadjson(n):return json.load(open(D/n))
def stats(v):
 v=np.asarray(v,float)
 return {'count':v.size,'min':float(v.min()),'P05':float(np.percentile(v,5)),'P50':float(np.percentile(v,50)),'P95':float(np.percentile(v,95)),'max':float(v.max())}
def ids():
 # 0..Q-1 outer wall cells, Q..2Q-1 inner wall cells, 2Q onwards
 # each original fixed rim triangle. This stable identity does NOT assert
 # correspondence of changed individual triangles.
 return np.concatenate((np.repeat(np.arange(2*Q),2),np.arange(2*Q,2*Q+(4748-2*T))))
CID=ids()
def map_face(shape,face):
 return int(CID[face])
def pair_set(FP,selfsame=False):
 if selfsame:return {tuple(sorted((map_face(None,a),map_face(None,b))))for a,b in FP}
 return {(map_face(None,a),map_face(None,b))for a,b in FP}
def src_context(P,parts):
 """Exact original fixed context native faces, geometry unchanged by I-only edits."""
 lo=P.min(0);hi=P.max(0);pp=[];ff=[];labels=[];off=0
 for z in parts:
    if z.name in NAMES:continue
    if np.any(z.points.max(0)<lo)or np.any(z.points.min(0)>hi):continue
    t=z.points[z.triangles];ok=((t.max(1)>=lo)&(t.min(1)<=hi)).all(1);f=z.triangles[ok]
    if not len(f):continue
    pp.append(z.points);ff.append(f+off);off+=len(z.points);labels.extend((z.name,int(i))for i in np.flatnonzero(ok))
 assert pp
 return np.concatenate(pp),np.concatenate(ff),labels
def ctx_set(P,F,ctx):
 pp,ff,lab=ctx;pair=cross_exact(P,F,pp,ff)
 return pair,{(map_face(None,a),lab[b][0],lab[b][1])for a,b in pair}
def self_set(P,F,rest):
 _,first,inv=exact_weld(rest,F);assert np.max(np.linalg.norm(P-P[first][inv],axis=1))<=1e-8
 f=inv[F];a=exact(P[first],f,np.ones(len(F),bool));return a,pair_set(a,True)
def gapset(m):
 return set(np.flatnonzero(np.any(m['signed']<=0,axis=2).ravel()).tolist())
def dep(P,z,rs):
 q=quad_ids();which=np.zeros(Q,bool);which[rs['selectedAlternateCellIDs']]=True
 out=[]
 for k in (0,K):
    p=P[q+k]
    # Exact peak common-square piecewise-linear displacement at intersecting
    # diagonals. Identical grid edges; original and alternate surfaces are affine
    # on the four overlay subtriangles. Their difference is zero at corners and
    # maximal at center, so this is not only a midpoint approximation.
    dev=np.linalg.norm((p[:,1]+p[:,2]-p[:,0]-p[:,3])/2,axis=1)*1000
    out.append(np.where(which,dev,0))
 return np.stack(out)
def pair_summary(raw,sp,source_raw,source_sp):
 return {'actualStrictTrianglePairOccurrences':len(raw),'actualSourceStrictTrianglePairOccurrences':len(source_raw),'actualStableCellPairCount':len(sp),'actualSourceStableCellPairCount':len(source_sp),'actualNewStableCellPairs':len(sp-source_sp),'actualLostStableCellPairs':len(source_sp-sp),'firstNewStableCells':sorted(sp-source_sp)[:12],'scope':'Cell identities include wall index and fixed rim triangle, not exact individual triangle identity after diagonal change.'}
if __name__=='__main__':
 for l in (D/'prereg.sha256').read_text().splitlines():
    h,p=l.split(maxsplit=1);assert S(D/p)==h
 cfg=loadjson('config.json');rec=loadjson('candidate-receipt.json');assert rec['actualPreregSHA256']==S(D/'prereg.sha256');g,p=get_source();models={'Original':p,**{a:PosedGLB(D/'candidates'/f'{a}.glb')for a in ('A','B')}}
 source={n:part(g,p,n)for n in NAMES};exact_native={a:verify(g,p,D/'candidates'/f'{a}.glb',rec['arms'][a])for a in ('A','B')}
 O=D/'private-geometry';O.mkdir(exist_ok=False);rows=[];collect={a:{n:{'turn':[],'q':[],'deviation':[]}for n in NAMES}for a in ('Original','A','B')}
 for c in cfg['heldStates']:
    t0=time.monotonic();z={a:m.parts(clip=c['clip'],time=c['time'])for a,m in models.items()};d={a:{x.name:x for x in v}for a,v in z.items()};assert all(set(d[a])==set(d['Original'])for a in ('A','B'))
    for a in ('A','B'):
      for n,v in d['Original'].items():
        q=d[a][n];assert np.array_equal(v.points,q.points)
        if n not in NAMES:assert np.array_equal(v.triangles,q.triangles)
    row={'actualCase':c,'actualExactAllNativeWorldVertices':True,'actualExactOutsideSourceTriangles':True,'shells':{},'betweenShells':{}}
    for n in NAMES:
        ref=d['Original'][n];P,F=ref.points,ref.triangles;ctx=src_context(P,z['Original']);st={}
        sraw,sset=self_set(P,F,source[n]['raw']['POSITION']);cr,cs=ctx_set(P,F,ctx);m0=cell_measures(P,F);bad0=gapset(m0)
        np.savez_compressed(O/f'{c["id"]}-{n[:-2]}-Original-contact.npz',selfTrianglePairs=sraw,contextTrianglePairs=cr,contextFaceIDs=np.asarray(ctx[2],str),wallCellFacingIDs=np.array(sorted(bad0),int))
        base={'sourceOriginal':smry(P,F),'actualSourceNonpositiveGapFacingCellWallCount':len(bad0),'actualSourceSelfTrianglePairCount':len(sraw),'actualSourceSelfStableCellPairCount':len(sset),'actualSourceContextTrianglePairCount':len(cr),'actualSourceContextStableCellPairCount':len(cs),'actualFixedOriginalContextFaceCount':len(ctx[2]),'arms':{}}
        for a in ('Original','A','B'):
          v=d[a][n];p1,f=v.points,v.triangles;m=cell_measures(p1,f);err=np.zeros((2,Q),float) if a=='Original'else dep(p1,source[n],rec['arms'][a]['shells'][n]);cc=collect[a][n];cc['turn'].append(m['turn'].ravel());cc['q'].append(m['q'].ravel());cc['deviation'].append(err.ravel())
          if a=='Original':continue
          sr,ss=self_set(p1,f,source[n]['raw']['POSITION']);rr,rc=ctx_set(p1,f,ctx);bad=gapset(m);new=bad-bad0
          st={'outline':smry(p1,f),'actualNonpositiveGapFacingCellWallCount':len(bad),'actualNewNonpositiveGapFacingCellWallIDs':len(new),'actualFirstNewNonpositiveCellWalls':sorted(new)[:12],'actualPeakCorrespondedParametricSurfaceDeviationMm':stats(err.ravel()),'actualNonzeroParametricDisplacementCellWallCount':int(np.count_nonzero(err)),'actualChangedCellWallDeviationP95Mm':float(np.percentile(err[err>0],95))if np.any(err>0)else 0.,'self':pair_summary(sr,ss,sraw,sset),'fixedContext':pair_summary(rr,rc,cr,cs)}
          np.savez_compressed(O/f'{c["id"]}-{n[:-2]}-{a}-contact.npz',selfTrianglePairs=sr,contextTrianglePairs=rr,newSelfStableCells=np.asarray(sorted(ss-sset),int).reshape(-1,2),newContextStableCells=np.asarray(sorted(rc-cs),str).reshape(-1,3),wallCellFacingIDs=np.array(sorted(bad),int))
          base['arms'][a]=st
        row['shells'][n]=base
    pair={}
    for a in models:
       x,y=[d[a][n]for n in NAMES];r=cross_exact(x.points,x.triangles,y.points,y.triangles);pair[a]=(r,pair_set(r))
       np.save(O/f'{c["id"]}-between-shells-{a}.npy',r)
    row['betweenShells']={a:pair_summary(*pair[a],*pair['Original'])for a in ('A','B')}
    row['actualGeometrySeconds']=time.monotonic()-t0;rows.append(row)
    print(c['id'],[(n,v['sourceOriginal']['nativeWithinCellHingeDegreesP95Max'],[(a,t['outline']['nativeWithinCellHingeDegreesP95Max'],t['actualNewNonpositiveGapFacingCellWallIDs'],t['self']['actualNewStableCellPairs'],t['fixedContext']['actualNewStableCellPairs'])for a,t in v['arms'].items()])for n,v in row['shells'].items()],row['actualGeometrySeconds'],flush=True)
 agg={}
 for a,v in collect.items():
    per={}
    for n,w in v.items():
        per[n]={'turnDegrees':stats(np.concatenate(w['turn'])),'quality':stats(np.concatenate(w['q'])),'parametricDeviationMm':stats(np.concatenate(w['deviation'])),'hingeOver30Count':int(sum(np.count_nonzero(x>30)for x in w['turn']))}
    aturn=np.concatenate([x for p in v.values()for x in p['turn']]);aq=np.concatenate([x for p in v.values()for x in p['q']]);ad=np.concatenate([x for p in v.values()for x in p['deviation']])
    agg[a]={'pooledHingeDegrees':stats(aturn),'pooledQuality':stats(aq),'pooledParametricDeviationMm':stats(ad),'pooledHingeOver30Count':int((aturn>30).sum()),'perShell':per}
    if a!='Original':
        agg[a]['newSourceRelativeNonpositiveFacingCellWallOccurrences']=sum(v['arms'][a]['actualNewNonpositiveGapFacingCellWallIDs']for r in rows for v in r['shells'].values())
        for kind in ('self','fixedContext'):
            agg[a]['newSourceRelative'+kind+'StableCellPairOccurrences']=sum(v['arms'][a][kind]['actualNewStableCellPairs']for r in rows for v in r['shells'].values())
            agg[a]['raw'+kind+'StrictTriangleOccurrenceTotal']=sum(v['arms'][a][kind]['actualStrictTrianglePairOccurrences']for r in rows for v in r['shells'].values())
        agg[a]['newBetweenShellStableCellPairOccurrences']=sum(r['betweenShells'][a]['actualNewStableCellPairs']for r in rows)
 (D/'geometry-result.json').write_text(json.dumps({'scope':'Actual known-source fixed paired wall, six held native poses, no vertex changes. Stable native cell-wall / unchanged source rim triangle identities, fixed original context face IDs, not raw flipped-target triangle identity. Strict proper crossings only, no swept guarantee. Geometry surface difference is maximum at center for common parameter-square overlay; inherited actual source wall gap/facing not repaired by I-only.','actualSourceSHA256':SH,'actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'actualExactRawNativeReadback':exact_native,'heldRows':rows,'heldAggregate':agg,'privateWitnessSHA256':{f.name:S(f)for f in sorted(O.iterdir())}},indent=2,allow_nan=False)+'\n')
