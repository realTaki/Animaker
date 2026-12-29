"""Actual post-hoc local visualization of the already computed Medium hand intersection IDs.
Same original existing native GLB, same frozen weights, no fitting and no metric update.
"""
from body_model import *
from base.qa.posed_glb import PosedGLB
from PIL import Image,ImageDraw,ImageFont
E=json.loads((D/'results/evaluation.json').read_text());J=json.loads((D/'results/candidate-freeze.json').read_text())
c=next(x for x in E['actualCases']if x['actualAuthorTarget']['actualAuthorGlobalKey']=='All_M')
f=next(x for x in J['actualCases']if x['case']==c['case'])
pairs=np.asarray(c['actualNativeStates']['rest']['arms']['B']['newStrictPairIDs']);assert len(pairs)==14
glb=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-original-copy.glb');assert sha(glb)==E['actualNativeGLBSourceSHA']
g=PosedGLB(glb);p=g.doc['meshes'][0]['primitives'][0];ids=g.array(p['attributes']['_SOURCE_VERTEX_ID']).ravel().astype(int);ix=g.array(p['indices']).reshape(-1,3).astype(int)
ux,first,rev=np.unique(ids,return_index=True,return_inverse=True);F=rev[ix]
models={'Source':g.parts(morphs={'All_M':1.})[0].points[first]}
for a in f['arms']:models[a['arm']]=g.parts(morphs=a['nativeLocalShapeWeights'])[0].points[first]
Q=models['B'];center=Q[F[pairs]].mean((1,2));pos=center[:,0]>0;side=pos if pos.sum()>=len(pos)-pos.sum() else ~pos
subset=pairs[side];V=Q[F[subset]].reshape(-1,3);target=(V.min(0)+V.max(0))/2;span=max(.035,np.ptp(V,axis=0).max()*2.2)
board=Image.new('RGB',(1006,754),(245,248,250));draw=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n)
draw.text((10,10),'Actual Medium native hand contact witness (post-hoc local camera)',font=font(22),fill=(15,30,45))
draw.text((10,41),f'All 14 rest novel strict IDs are hand/digit vs hand/digit; {len(subset)} on displayed side. Not visible paint.',font=font(14),fill=(45,52,65))
titles=['Exact author native','Dense A (no novel)','Sparse B (actual IDs outlined)']
for j,t in enumerate(titles):draw.text((8+332*j,73),t,font=font(16),fill=(25,35,45))
for row,(yaw,pitch) in enumerate([(0,0),(30,35)]):
    cam=Camera(target,span,yaw,pitch,(324,324))
    for j,(name,pp)in enumerate(models.items()):
        xyz=cam(pp);hit,bc,dep=raster(xyz,F,cam.size,one_sided=False);im=Image.fromarray(clay(pp,F,hit,cam))
        if name=='B':
            d=ImageDraw.Draw(im)
            # Actual strict crossing triangle pairs. Draw projected selected edges even when occluded, explicitly diagnostic.
            for ab in subset:
                for ci,tidx in enumerate(ab):
                    v=xyz[F[tidx],:2];d.line([tuple(x)for x in v]+[tuple(v[0])],fill=(220,31,51)if ci==0 else (21,101,220),width=1)
        board.paste(im,(8+j*332,100+row*324))
        draw.text((10+j*332,103+row*324),f'{yaw}° / pitch {pitch}°',fill=(30,40,52),font=font(12))
board.save(D/'results/actual-hand-contact-witness.jpg',quality=92)
out={'actualEvaluationSHA':sha(D/'results/evaluation.json'),'actualCandidateFreezeSHA':sha(D/'results/candidate-freeze.json'),'case':c['case'],'state':'rest','totalOriginalNovelStrictPairIDs':len(pairs),'displayedSubsetPairIDs':subset.tolist(),'localCameraCenterM':target.tolist(),'localCameraSpanM':float(span),'boardSHA':sha(D/'results/actual-hand-contact-witness.jpg'),'scope':'Posthoc local projected-outline diagnostic from exact source native weight overrides and real already evaluated pair IDs; red/blue projected triangle edges may be occluded. Not a newly fitted/held gate.'}
(D/'results/actual-hand-contact-witness.json').write_text(json.dumps(out,indent=2));print(out)
