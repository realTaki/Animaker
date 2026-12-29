"""Read-only postfreeze source-native visibility attribution, not a new candidate or gate; no body-only images saved."""
from model import *
m=Body();truth=json.loads((D/'truth-private/target-lock.json').read_text());ev=json.loads((D/'results/evaluation.json').read_text());out={}
for cid,t in truth.items():
 if not ev['actualCases'][cid]['sourceQualified']:continue
 P=np.load(D/f'truth-private/{cid}-P.npy');assert sha(D/f'truth-private/{cid}-P.npy')==t['actualTargetPSHA'];assert np.array_equal(P,m.points(t['actualAuthorKey'],1))
 active=np.flatnonzero(np.linalg.norm(P[:m.body_n]-m.P[:m.body_n],axis=1)>1e-7);full=[];bare=[]
 for yaw in TRAIN:
  _,_,hit=m.render(P,yaw,extra=True);full.extend(m.visible_body_vertex_ids(hit).tolist())
  cam=Camera(CENTER,SPAN,yaw,0,(256,256));hit,_,_=raster(cam(P[:m.body_n]),m.F[:m.body_t],cam.size,one_sided=False);h=inside(hit);v=np.unique(m.F[np.unique(h[h>=0])]);bare.extend(v.tolist())
 a=np.intersect1d(active,np.unique(full));b=np.intersect1d(active,np.unique(bare));hidden=np.setdiff1d(active,a);occluded=np.intersect1d(hidden,b);other=np.setdiff1d(hidden,occluded)
 assert len(hidden)==t['hiddenSignificantBodyActiveV']
 out[cid]={'actualSourceAuthorKey':t['actualAuthorKey'],'actualNativeActiveV':len(active),'actualActiveVisibleWinningClothedBodyFaces':len(a),'actualNativeActiveUnobservedWinningClothedFaces':len(hidden),'actualHiddenButWouldBeVisibleWithGarmentOmittedSameViewV':len(occluded),'actualHiddenBothAssembledAndGarmentOmittedV':len(other),'actualUnobservedDueToGarmentWitnessFraction':len(occluded)/len(hidden)}
rec={'actualEvaluationSHA':sha(D/'results/evaluation.json'),'sourceActualPrivateLockSHA':sha(D/'truth-private/target-lock.json'),'readOnlyDiagnostic':True,'scope':'Actual postfreeze source-only same camera/geometry visibility attribution, body winner triangles without garment vs assembled; no new candidate, no body-only image/material output, not a gate or continuous surface visibility claim','cases':out}
save_json(D/'results/visibility-attribution.json',rec);print(json.dumps(rec,indent=2));print('SHA',sha(D/'results/visibility-attribution.json'))
