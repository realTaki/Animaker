"""Predict continuous local tangents from actual native P/I/J/W + clip bone transforms only; no posed vertices."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent;R=Path(__import__('os').environ['ANIMAKE_E12_REPO']);sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
D=Path(__import__('os').environ['ANIMAKE_E12_SOURCE_DIR']);NAMES=('PC','Mobile');NPZPIN=('0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','c7e7cef3e9870da698e98126a747bacb2987f9c4ea02aa6b95b610c2c9642cf1');GLBPIN=('00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71');CLIPS=('Elbow_L_60','Knee_L_60');TIMES=(.23,.61,.97,1.37)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ha(p):return hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def norm(a):
    d=np.linalg.norm(a,axis=-1,keepdims=True);return np.divide(a,d,out=np.zeros_like(a),where=d>1e-12)
def source(n):
    i=NAMES.index(n);pp=D/f'{n}-source-private.npz';gg=D/f'{n}-original-copy.glb';assert sha(pp)==NPZPIN[i]and sha(gg)==GLBPIN[i];d=np.load(pp);m=PosedGLB(gg);pr=m.doc['meshes'][0]['primitives'][0];at=pr['attributes'];sid=np.asarray(m.array(at['_SOURCE_VERTEX_ID']),int).ravel();u,ii=np.unique(sid,return_index=True);assert np.array_equal(u,np.arange(len(u)));I=np.asarray(m.array(pr['indices']),int).reshape(-1,3);F=sid[I];Praw=np.asarray(m.array(at['POSITION']),float);P=Praw[ii];assert np.array_equal(F,d['F'])and np.array_equal(Praw,P[sid])and np.array_equal(Praw,d['P'][sid].astype('<f4'));Jr=np.asarray(m.array(at['JOINTS_0']),int);Wr=np.asarray(m.array(at['WEIGHTS_0']),float);assert np.array_equal(Jr,Jr[ii][sid])and np.array_equal(Wr,Wr[ii][sid]);assert np.isfinite(Wr).all()and Wr.sum(1).min()>0;J=Jr[ii];W=Wr[ii];W=W/W.sum(1,keepdims=True);nd=m.nodes[next(i for i in m.shown if 'mesh'in m.nodes[i])];skin=m.doc['skins'][nd['skin']];names=[m.nodes[j]['name']for j in skin['joints']];ib=m.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);full=np.zeros((len(P),len(names)));np.add.at(full,(np.arange(len(P))[:,None],J),W);assert np.max(abs(full.sum(1)-1))<1e-12
    return {'model':m,'P':P,'F':F,'Praw':Praw,'sid':sid,'ii':ii,'I':I,'Jraw':Jr,'Wraw':Wr,'skin':skin,'ib':ib,'fullW':full,'nativeSourceAttributes':at,'actualSourceRawNeutralSHA':ha(Praw),'actualSourceWeightSHA':ha(full),'actualSourceI_SHA':ha(F)}
def mask_source(s,clip):
    m=s['model'];ch=m.clip(clip)['channels'];assert len(ch)==1;node=ch[0]['target']['node'];desc={node};old=set()
    while old!=desc:old=desc.copy();desc.update(i for i,j in m.parent.items()if j in old)
    q=s['fullW'][:,[i for i,x in enumerate(s['skin']['joints'])if x in desc]].sum(1);a=q[s['F']];var=np.ptp(a,axis=1);return (var>.05)&(a.max(1)>.05)&(a.min(1)<.95)
def matrices(s,clip,t):
    m=s['model'];pose=m.world(moved=m._at_time(clip,t));M=np.asarray([pose[j]for j in s['skin']['joints']])@s['ib'];assert np.isfinite(M).all();return M

def tangent_condition(E,Rinv):
    J=E.transpose(0,2,1)@Rinv;sv=np.linalg.svd(J,compute_uv=False);return sv[:,0]/np.maximum(sv[:,-1],1e-300),sv[:,-1]

def main():
    t0=time.perf_counter();assert sha(ROOT/'protocol.md')==(ROOT/'protocol.sha256').read_text().split()[0];assert sha(ROOT/'neutral-gradient-qualification.json')=='4b3a3b69a205271bfa060c3e4d019bec7c6d11e66887eff3823a3802304506f4';qual=json.loads((ROOT/'neutral-gradient-qualification.json').read_text());r={'protocolSHA':sha(ROOT/'protocol.md'),'nativeNeutralWeightQualificationSHA':sha(ROOT/'neutral-gradient-qualification.json'),'nativeSourceGLBSHA':list(GLBPIN),'nativeSourceNPZSHA':list(NPZPIN),'heldTimes':list(TIMES),'posedNativeVertexTruthAccessedByPredictor':False,'sourceFilesUnmodified':True,'cases':[]};allout={}
    for n in NAMES:
        s=source(n);P,F,W=s['P'],s['F'],s['fullW'];
        for clip in CLIPS:
            t1=time.perf_counter();sel=mask_source(s,clip);assert ha(sel)==qual['sources'][n]['cases'][clip]['fixedNeutralFaceSelectionSHA'];chosen=np.flatnonzero(sel);f=F[chosen];p=P[f];e=p[:,1:]-p[:,0:1];c0=np.cross(e[:,0],e[:,1]);rnorm=norm(c0);rlen=np.linalg.norm(c0,axis=1);assert not np.any(rlen<1e-12);pc=p.mean(1);w=W[f];wc=w.mean(1);dw=w[:,1:]-w[:,0:1];_,U=np.linalg.qr(e.transpose(0,2,1));Rinv=np.linalg.inv(U);assert np.isfinite(Rinv).all();case={'variant':n,'clip':clip,'nativeSourceOriginalP_SHA':s['actualSourceRawNeutralSHA'],'nativeSourceOriginalI_SHA':s['actualSourceI_SHA'],'nativeSourceNormalizedW_SHA':s['actualSourceWeightSHA'],'actualSourceFixedSelectionSHA':ha(sel),'actualSourceSelectedTriangleCount':len(f),'restPhysicalNondegenerateSelected':bool((rlen>=1e-12).all()),'states':[]};
            for ti,t in enumerate((0.,)+TIMES):
                start=time.perf_counter();M=matrices(s,clip,t);rot=M[:,:3,:3];trans=M[:,:3,3];Abar=np.einsum('fj,jab->fab',wc,rot);A=np.einsum('fij,fkj->fki',Abar,e);atcent=np.einsum('jab,fb->fja',rot,pc)+trans[None];G=np.einsum('fkj,fji->fki',dw,atcent);B=A+G;det=np.linalg.det(Abar);sv=np.linalg.svd(Abar,compute_uv=False);regular=(det>0)&(sv[:,-1]>=.1);ainv=np.zeros_like(rnorm);ainv[regular]=norm(np.linalg.solve(Abar[regular].transpose(0,2,1),rnorm[regular,:,None])[...,0]);aN=norm(np.cross(A[:,0],A[:,1]));bN=norm(np.cross(B[:,0],B[:,1]));adirect=norm(np.einsum('fij,fj->fi',Abar,rnorm));aC,aMin=tangent_condition(A,Rinv);bC,bMin=tangent_condition(B,Rinv);aX=np.linalg.norm(np.cross(A[:,0],A[:,1]),axis=1);bX=np.linalg.norm(np.cross(B[:,0],B[:,1]),axis=1);aOK=np.isfinite(A).all((1,2))&np.isfinite(aN).all(1)&regular&(aX>=1e-12)&(aC<=100);bOK=np.isfinite(B).all((1,2))&np.isfinite(bN).all(1)&regular&(bX>=1e-12)&(bC<=100);diff=float(np.max(np.linalg.norm(aN[regular]-ainv[regular],axis=1)))if regular.any()else None;assert diff is None or diff<1e-10
                if t==0.:assert np.max(abs(G))<1e-6 and np.max(abs(A-e))<1e-6 and np.max(abs(B-e))<1e-6
                name=n+'_'+clip+'_'+str(ti);allout.update({name+'_A':A,name+'_B':B,name+'_direct':adirect,name+'_validA':aOK,name+'_validB':bOK,name+'_selected':chosen});case['states'].append({'time':t,'separateRestDiagnostic':t==0.,'predictionPrivateKeyPrefix':name,'actualNativeJointMatrixSHA':ha(M),'actualGradientTangentTermAreaWeightedRMSRelative':float(np.sqrt(np.average(np.sum(G*G,axis=(1,2))/np.sum(e*e,axis=(1,2)),weights=rlen))),'AbarMinSingular':float(sv[:,-1].min()),'AbarDeterminantMin':float(det.min()),'AbarInverseTransposeCrossEquivalenceVectorMaxError':diff,'A':{'validSelectedTriangleCount':int(aOK.sum()),'tangentMaxCondition':float(aC.max()),'tangentMinSingular':float(aMin.min()),'normalUnitMaxError':float(np.max(abs(np.linalg.norm(aN,axis=1)-1))),'tangentSHA':ha(A)},'B':{'validSelectedTriangleCount':int(bOK.sum()),'tangentMaxCondition':float(bC.max()),'tangentMinSingular':float(bMin.min()),'normalUnitMaxError':float(np.max(abs(np.linalg.norm(bN,axis=1)-1))),'tangentSHA':ha(B)},'seconds':time.perf_counter()-start})
            case['actualSourceOnlyCaseSec']=time.perf_counter()-t1;r['cases'].append(case)
    np.savez_compressed(ROOT/'predictions-private/paired-tangent-fields.npz',**allout);r['predictionPrivateArraysSHA']=sha(ROOT/'predictions-private/paired-tangent-fields.npz');r['sourceOnlyPredictionSec']=time.perf_counter()-t0;dump(ROOT/'results/prediction-freeze.json',r);print(json.dumps(r,indent=2))
if __name__=='__main__':main()
