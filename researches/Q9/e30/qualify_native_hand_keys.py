"""Original actual native source key eligibility and source local physical scope. No target views/fit."""
from pathlib import Path
import json,hashlib,sys,numpy as np
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
from base.qa.strict_crossing_gate import exact
from PIL import Image
S=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-source-private.npz');GLB=Path('${ANIMAKE_SIROINO_BUDGET_STUDY}/PC-original-copy.glb')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'and sha(GLB)=='00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029'
a=np.load(S);P,F=a['P'],a['F'];names=list(a['morph_names']);M=a['morphP'];sel=(P[F,0].min(1)>=.32)
sid=np.flatnonzero(sel);v=np.unique(F[sel]);g=PosedGLB(GLB);p=g.doc['meshes'][0]['primitives'][0];rawids=g.array(p['attributes']['_SOURCE_VERTEX_ID']).ravel().astype(int);I=g.array(p['indices']).ravel().reshape(-1,3).astype(int);assert np.array_equal(rawids[I],F)
ids,first,rev=np.unique(rawids,return_index=True,return_inverse=True);FF=rev[I]
out={'originalSourceArraySHA':sha(S),'sourceGLBSHA':sha(GLB),'selectedNativePositiveForearmHandTriangles':len(sid),'selectedOriginalV':len(v),'sourceSelection':'all original face vertices x>=.32m; true physical source original vertex indices, no target geometry passed to fitter. Existing native source original diagnostic Finger_L_curl real standard GLB sample only.'}
q=[]
for k in ['neutral','Hand_M','LowerArm_M','LowerArm_Slim','LowerArm_L']:
    morph={}if k=='neutral'else{k:1.0};d=np.zeros_like(P)if k=='neutral'else M[names.index(k)];mag=np.linalg.norm(d,axis=1)
    rec={'originalNativeKey':k,'sourceChangedNativeVAll':int((mag>1e-7).sum()),'sourceChangedPositiveLocalV':int((mag[v]>1e-7).sum()),'sourceMaxLocalShiftMM':float(mag[v].max()*1000),'sourceMaxAllShiftMM':float(mag.max()*1000),'states':[]}
    for state,clip,t in [('rest',None,0.),('fingerCurlHalf','Finger_L_curl',.5),('fingerCurlFull','Finger_L_curl',1.)]:
        z=g.parts(morphs=morph,clip=clip,time=t)[0].points;assert np.isfinite(z).all()and abs(z-z[first][rev]).max()<1e-10
        x=z[first];tri=x[FF[sid]];ar=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        # Preflight only local internal strict, source prospective context gate to be specified in protocol.
        s=exact(x,FF[sid],np.ones(len(sid),bool))
        rec['states'].append({'state':state,'actualNativeLocalStrictSelfPairs':len(s),'actualNativeLocalDegenerate':int((ar<1e-12).sum())})
    q.append(rec);print(k,rec['sourceChangedPositiveLocalV'],round(rec['sourceMaxLocalShiftMM'],4),[(x['state'],x['actualNativeLocalStrictSelfPairs'],x['actualNativeLocalDegenerate'])for x in rec['states']],flush=True)
out['actualAuthorNativeLocalOptions']=q
# Actual source close-crop left forearm clipping is intentional; verify each measured section's full transverse extent visible.
prior=json.loads((D/'neutral-resolution-qualification.json').read_text());rows={}
for arm,q in prior['neutralViews'].items():
    rows[arm]={}
    for mode,r in q.items():
        rgb=np.asarray(Image.open(D/f'neutral-{arm}-{mode}.png'));mask=np.any(rgb<240,axis=2);cam=r['camera'];s=512/cam['picture_height_m'];x=cam['target_m'][0]+(np.arange(512)+.5-256)/s
        allsafe=True;mins=[]
        for k in prior['worldXStationsM']:
            col=np.flatnonzero(abs(x-k)<=prior['worldXHalfSlabM']);allsafe=allsafe and len(col)>0 and bool(np.all(mask[:,col].any(0))) and not bool(mask[0,col].any()or mask[-1,col].any())
            mins.append(int(min(col.min(),511-col.max())))
        rows[arm][mode]={'actualBorderForegroundTopBottomLeftRight':[bool(mask[0].any()),bool(mask[-1].any()),bool(mask[:,0].any()),bool(mask[:,-1].any())],'all13MeasuredSlabColumnsVisibleAndUnclipped':bool(allsafe),'minStationImageXMarginPixels':min(mins),'actualPhysicalPixelMM':r['actualKnownGaugePixelMM']}
out['actualNeutralCropSupport']=rows;out['scope']='Source-only genuine original author native shape keys and existing original standard GLB diagnostic pose; actual neutral calibrated whole/local RGB source only. No target shape view rendering or estimation.'
(D/'native-hand-resolution-qualification.json').write_text(json.dumps(out,indent=2));print('actual crop support',rows)
