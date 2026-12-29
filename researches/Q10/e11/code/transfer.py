"""Geometric source-endpoint normal prediction only; selected authored normal targets are never read here."""
from pathlib import Path
import hashlib,json,struct,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=Path(__import__('os').environ['ANIMAKE_E11_REPO']);sys.path.insert(0,str(REPO/'base/qa'))
from posed_glb import PosedGLB
D=Path(__import__('os').environ['ANIMAKE_E11_SOURCE_DIR']);NAMES=('PC','Mobile');NPZPIN=('0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','c7e7cef3e9870da698e98126a747bacb2987f9c4ea02aa6b95b610c2c9642cf1');GLBPIN=('00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71');KEYS=('Highheels','Foot_Slim','Toe_Slim')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def unit(a):
    d=np.linalg.norm(a,axis=-1,keepdims=True);return np.divide(a,d,out=np.zeros_like(a),where=d>1e-12)
def normals(P,F):
    t=P[F];c=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);v=np.zeros_like(P)
    for i in range(3):np.add.at(v,F[:,i],c)
    return unit(v),np.linalg.norm(v,axis=1),np.linalg.norm(c,axis=1)
def rows(model):
    p=model.doc['meshes'][0]['primitives'][0];a=p['attributes'];sid=np.asarray(model.array(a['_SOURCE_VERTEX_ID']),int).ravel();u,ii=np.unique(sid,return_index=True);assert np.array_equal(u,np.arange(len(u)));F=np.asarray(model.array(p['indices']),int).reshape(-1,3);return p,a,sid,ii,F

def append_glb(src,dst,delta):
    raw=Path(src).read_bytes();n,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a;n2,t2=struct.unpack_from('<II',raw,20+n);assert t2==0x004e4942;doc=json.loads(raw[20:20+n]);original=raw[28+n:28+n+n2];b=bytearray(original);root=doc['meshes'][0];pr=root['primitives'][0];assert len(root['primitives'])==1
    def push(x):
        x=np.asarray(x,'<f4');assert np.isfinite(x).all();b.extend(b'\0'*((-len(b))%4));off=len(b);b.extend(x.tobytes());iv=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':x.nbytes,'target':34962});i=len(doc['accessors']);doc['accessors'].append({'bufferView':iv,'byteOffset':0,'componentType':5126,'count':len(x),'type':'VEC3','min':x.min(0).tolist(),'max':x.max(0).tolist()});return i
    for k,(dp,dn) in delta.items():
        ip,inn=push(dp),push(dn);pr['targets'].append({'POSITION':ip,'NORMAL':inn});root['extras']['targetNames'].append('Animake_predictN_'+k)
        if 'weights'in root:root['weights'].append(0.)
    doc['buffers'][0]['byteLength']=len(b);j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4);b.extend(b'\0'*((-len(b))%4));dst.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b);return {'sha256':sha(dst),'nativeOriginalBINPrefixExact':bytes(b[:len(original)])==original,'nativeOriginalBINPrefixBytes':len(original),'nativeOriginalShapeTargets':len(root['extras']['targetNames'])-len(delta),'newNativeNormalPredictTargets':len(delta)}

def main():
    t0=time.perf_counter();assert sha(ROOT/'protocol.md')==(ROOT/'protocol.sha256').read_text().split()[0];assert sha(ROOT/'convention-qualification.json')=='2ccfe58bfbc1baa51372288006194568535ad766a88aeeccae2fc1772079a2c6';rec={'protocolSHA':sha(ROOT/'protocol.md'),'actualDevelopmentQualificationSHA':sha(ROOT/'convention-qualification.json'),'sourceNPZSHA':list(NPZPIN),'sourceNativeGLBSHA':list(GLBPIN),'selectedAuthoredNormalDirectionsRead':False,'sources':{}}
    full_support={}
    for idx,n in enumerate(NAMES):
        t1=time.perf_counter();p=D/f'{n}-source-private.npz';g=D/f'{n}-original-copy.glb';assert sha(p)==NPZPIN[idx]and sha(g)==GLBPIN[idx];d=np.load(p);m=PosedGLB(g);P,F=d['P'],d['F'];pr,a,sid,ii,I=rows(m);assert np.array_equal(sid[I],F)and np.array_equal(m.array(a['POSITION']),P[sid].astype('<f4'));Nraw=np.asarray(m.array(a['NORMAL']),float);N0=unit(Nraw);assert np.isfinite(Nraw).all()and np.max(abs(np.linalg.norm(Nraw,axis=1)-1))<1e-6;g0,m0,f0=normals(P,F);nrec={'physicalV':len(P),'physicalT':len(F),'nativeRawRows':len(Nraw),'sourceNeutralNormalSHA':hasharr(Nraw),'sourceNeutralPhysicalPISHA':hasharr(P)+':'+hasharr(F),'sourceOriginalNMaxUnitResidual':float(np.max(abs(np.linalg.norm(Nraw,axis=1)-1))),'originalRawOwnerSHA':hasharr(sid),'nativeControls':{},'arms':{}};allout={a:{}for a in 'AB'};name=d['morph_names'].tolist()
        for k in KEYS:
            tt=time.perf_counter();j=name.index(k);dp=np.asarray(d['morphP'][j],float);rpd=np.asarray(m.array(pr['targets'][j]['POSITION']),float);assert np.array_equal(rpd,dp[sid].astype('<f4'));g1,m1,f1=normals(P+dp,F);v=np.cross(g0,g1);dd=np.sum(g0*g1,axis=1);ok=(m0>1e-12)&(m1>1e-12)&(1+dd>1e-8);vv=v[sid];c=dd[sid];rawA=N0+(g1-g0)[sid];cx=np.cross(vv,N0);rawB=N0+cx+np.divide(np.cross(vv,cx),1+c[:,None],out=np.zeros_like(cx),where=(1+c[:,None])>1e-8);safe=ok[sid]&(np.linalg.norm(rawA,axis=1)>1e-12)&(np.linalg.norm(rawB,axis=1)>1e-12);move=np.linalg.norm((g1-g0)[sid],axis=1)>1e-12;mask=safe&move
            A=np.zeros_like(Nraw);B=np.zeros_like(Nraw);A[mask]=unit(rawA[mask])-Nraw[mask];B[mask]=unit(rawB[mask])-Nraw[mask];assert all(np.isfinite(x).all()for x in (A,B));allout['A'][k]=(rpd,A);allout['B'][k]=(rpd,B)
            ac=np.flatnonzero(np.linalg.norm(dp,axis=1)>1e-7);one=np.unique(F[np.isin(F,ac).any(1)]);rowslocal=np.where(np.isin(sid,one)&(P[sid,1]<.22))[0];full_support[n+'_'+k]=rowslocal;nrec['nativeControls'][k]={'sourceActualPShapeSHA':hasharr(dp),'sourceActualPActiveV':len(ac),'sourceGeometryOneRingV':len(one),'fixedFootSupportNativeRows':len(rowslocal),'commonFallbackRawRows':int((~safe).sum()),'sourceActualPoseEndpointDegenerateT':int((f1<1e-12).sum()),'AActivePredictedNormalRawRows':int(np.sum(np.linalg.norm(A,axis=1)>1e-8)),'BActivePredictedNormalRawRows':int(np.sum(np.linalg.norm(B,axis=1)>1e-8)),'sourceOnlyElapsedSec':time.perf_counter()-tt}
        for arm,vals in allout.items():
            dst=ROOT/f'candidate-private/{n}-{arm}-normal.glb';u=append_glb(g,dst,vals);comp=PosedGLB(dst);pp,aa,s2,ii2,F2=rows(comp);assert pp['attributes']==pr['attributes']and pp['indices']==pr['indices']and pp['targets'][:len(pr['targets'])]==pr['targets']and np.array_equal(sid,s2)and np.array_equal(I,F2);assert all(comp.doc.get(x)==m.doc.get(x)for x in ('nodes','skins','animations','materials','scenes','textures','images','extensions','samplers'));assert comp.doc['accessors'][:len(m.doc['accessors'])]==m.doc['accessors'] and comp.doc['bufferViews'][:len(m.doc['bufferViews'])]==m.doc['bufferViews'];assert all(np.array_equal(comp.array(aa[i]),m.array(a[i]))for i in a)
            for j,(p0,n0)in enumerate(vals.values()):assert np.array_equal(comp.array(pp['targets'][-len(KEYS)+j]['POSITION']),p0.astype('<f4')) and np.array_equal(comp.array(pp['targets'][-len(KEYS)+j]['NORMAL']),n0.astype('<f4'))
            u['nativeRestOriginalAttrsIndicesAll98RigClipsExact']=True;u['newNativePNReadbackExact']=True;nrec['arms'][arm]=u
        nrec['actualPairedSourceOnlyElapsedSec']=time.perf_counter()-t1;rec['sources'][n]=nrec
    np.savez_compressed(ROOT/'candidate-private/source-support-only.npz',**full_support);rec['actualSourceFootSupportSHA']=sha(ROOT/'candidate-private/source-support-only.npz');rec['actualFourCandidatesSourceOnlyTotalSec']=time.perf_counter()-t0;dump(ROOT/'results/candidate-freeze.json',rec);print(json.dumps(rec,indent=2),flush=True)
if __name__=='__main__':main()
