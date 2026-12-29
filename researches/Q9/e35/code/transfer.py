"""Native source shape function transfer; target shape access is deliberately absent."""
from pathlib import Path
import copy,hashlib,json,struct,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=Path(__import__('os').environ['ANIMAKE_E35_REPO']);sys.path[:0]=[str(REPO/'base/qa'),str(REPO/'researches/Q9/e6')]
from posed_glb import PosedGLB
from geometry import closest_many
D=Path(__import__('os').environ['ANIMAKE_E35_SOURCE_DIR']);NAMES=('PC','Mobile');NPZPIN=('0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3','c7e7cef3e9870da698e98126a747bacb2987f9c4ea02aa6b95b610c2c9642cf1');GLBPIN=('00bef6f5b2e095a557ebab89c50f56a558ca7c3236210f55f67135c081292029','ce64af4973f646e6acf4e0f6ec6d52d2977208df048ea4b6b07c84b5d5748a71');KEYS=('Hand_M','LowerArm_M','LowerArm_Slim');SIG=(.33,.66)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hasharr(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def source_rows(m):
    p=m.doc['meshes'][0]['primitives'][0];at=p['attributes'];sid=np.asarray(m.array(at['_SOURCE_VERTEX_ID']),int).ravel();u,ii=np.unique(sid,return_index=True);assert np.array_equal(u,np.arange(len(u)));F=np.asarray(m.array(p['indices']),int).reshape(-1,3);return sid,ii,F,p
def state(m,ii,sid,clip=None,t=0,morphs=None):
    v=np.asarray(m.parts(clip=clip,time=t,morphs=morphs)[0].points,float);assert np.isfinite(v).all() and np.max(abs(v-v[ii][sid]))<1e-8;return v[ii]
def unit(a):
    d=np.linalg.norm(a,axis=1,keepdims=True);return np.divide(a,d,out=np.zeros_like(a),where=d>1e-14)
def nfield(P,F):
    t=P[F];v=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);out=np.zeros_like(P)
    for j in range(3):np.add.at(out,F[:,j],v)
    return unit(out)
def delta_normal(P,N,F,d):
    a=nfield(P,F);b=nfield(P+d,F);v=np.cross(a,b);c=np.einsum('ni,ni->n',a,b);u=np.cross(v,N);den=1+c;take=(den>1e-8)&(np.linalg.norm(a,axis=1)>.5)&(np.linalg.norm(b,axis=1)>.5)&(np.linalg.norm(v,axis=1)>1e-12);result=N.copy();result[take]=unit(N[take]+u[take]+np.cross(v[take],u[take])/den[take,None]);return result-N

def exhaustive(x,T):
    # Independent full triangle roster, no centroid bound pruning. Orthogonal plane candidate and exact edge boundaries.
    a,b,c=np.moveaxis(T,1,0);e=b-a;f=c-a;v=x-a;aa=np.sum(e*e,axis=1);bb=np.sum(e*f,axis=1);cc=np.sum(f*f,axis=1);d=aa*cc-bb*bb;u=np.divide(cc*np.sum(e*v,axis=1)-bb*np.sum(f*v,axis=1),d,out=np.zeros_like(d),where=d>1e-30);w=np.divide(aa*np.sum(f*v,axis=1)-bb*np.sum(e*v,axis=1),d,out=np.zeros_like(d),where=d>1e-30);point=a+u[:,None]*e+w[:,None]*f;dist=np.sum((point-x)**2,axis=1);dist[(d<=1e-30)|(u<0)|(w<0)|(u+w>1)]=np.inf
    for start,end in ((a,b),(b,c),(c,a)):
        ee=end-start;dd=np.sum(ee*ee,axis=1);r=np.clip(np.divide(np.sum((x-start)*ee,axis=1),dd,out=np.zeros_like(dd),where=dd>1e-30),0,1);h=start+r[:,None]*ee;dist=np.minimum(dist,np.sum((h-x)**2,axis=1))
    return float(np.sqrt(dist.min()))

def append_glb(src,dst,delta):
    raw=Path(src).read_bytes();n,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a;n2,t2=struct.unpack_from('<II',raw,20+n);assert t2==0x004e4942;doc=json.loads(raw[20:20+n]);orig=raw[28+n:28+n+n2];b=bytearray(orig);root=doc['meshes'][0];prims=root['primitives'];assert len(prims)==1
    def push(a):
        a=np.asarray(a,'<f4');assert np.isfinite(a).all();b.extend(b'\0'*((-len(b))%4));offset=len(b);b.extend(a.tobytes());v=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':a.nbytes,'target':34962});i=len(doc['accessors']);doc['accessors'].append({'bufferView':v,'byteOffset':0,'componentType':5126,'count':len(a),'type':'VEC3','min':a.min(0).tolist(),'max':a.max(0).tolist()});return i
    for key,(dp,dn) in delta.items():
        a,bn=push(dp),push(dn);prims[0]['targets'].append({'POSITION':a,'NORMAL':bn});root['extras']['targetNames'].append('Animake_transfer_'+key)
        if 'weights'in root:root['weights'].append(0.)
    doc['buffers'][0]['byteLength']=len(b);j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*((-len(j))%4);b.extend(b'\0'*((-len(b))%4));out=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b;Path(dst).write_bytes(out)
    return {'originalBINPrefixExact':bytes(b[:len(orig)])==orig,'sourceOriginalBINBytes':len(orig),'sourceNativeOriginalTargets':len(root['extras']['targetNames'])-len(delta),'newTargets':len(delta),'sha256':sha(dst)}

def main():
    t0=time.perf_counter();assert sha(ROOT/'protocol.md')==(ROOT/'protocol.sha256').read_text().split()[0];assert sha(ROOT/'neutral-qualification.json')=='f7acbb9c957932937add5bd7c474ae13e59e396287bea3dcdb7c81477920bc73';npz=[D/f'{n}-source-private.npz'for n in NAMES];glb=[D/f'{n}-original-copy.glb'for n in NAMES];assert tuple(map(sha,npz))==NPZPIN and tuple(map(sha,glb))==GLBPIN
    source,target=map(np.load,npz);models=list(map(PosedGLB,glb));S,T=source['P'],target['P'];SF,TF=source['F'],target['F'];rows=[source_rows(m)for m in models];(sid,si,siF,sp),(tid,ti,tiF,tp)=rows;assert np.array_equal(sid[siF],SF)and np.array_equal(tid[tiF],TF);assert np.array_equal(models[0].array(sp['attributes']['POSITION']),S[sid].astype('<f4'))and np.array_equal(models[1].array(tp['attributes']['POSITION']),T[tid].astype('<f4'));assert np.array_equal(source['joints'],target['joints'])and np.array_equal(source['bind'],target['bind']);
    # Explicit target neutral and actual diagnostic clips only; target shape arrays intentionally never accessed.
    native=[state(m,ii,ids)for m,(ids,ii,_,_)in zip(models,rows)];disp=[]
    for t in SIG:disp.append([state(m,ii,ids,'Finger_L_curl',t)-q for m,(ids,ii,_,_),q in zip(models,rows,native)])
    Afeat=[S,T];Bfeat=[np.concatenate([p]+[d[k]/np.sqrt(2.)for d in disp],axis=1)for k,p in enumerate(Afeat)];assert all(np.isfinite(a).all()for a in Afeat+Bfeat)
    rec={'protocolSHA':sha(ROOT/'protocol.md'),'sourceNeutralQualificationSHA':sha(ROOT/'neutral-qualification.json'),'sourceNPZSHA':list(NPZPIN),'sourceGLBSHA':list(GLBPIN),'sourceRigClipTimes':list(SIG),'sourceRigFeatureMotionNormalization':1/np.sqrt(2.),'sourceT':len(SF),'targetV':len(T),'targetT':len(TF),'sourceTargetBindExact':True,'calls':{},'controls':{},'arms':{}}
    pairs={};left=np.flatnonzero(T[:,0]>.39);check=np.unique(np.r_[np.linspace(0,len(T)-1,20,dtype=int),left[np.linspace(0,len(left)-1,10,dtype=int)]])
    for arm,feat in [('A',Afeat),('B',Bfeat)]:
        a=time.perf_counter();i,b,h,d=closest_many(feat[0],SF,feat[1]);sec=time.perf_counter()-a;assert len(i)==len(T) and len(b)==len(T) and i.min()>=0 and i.max()<len(SF) and np.isfinite(b).all() and b.min()>=-1e-10 and np.max(abs(b.sum(1)-1))<1e-10;assert np.max(np.linalg.norm(h-np.einsum('ni,nij->nj',b,feat[0][SF[i]]),axis=1))<1e-10
        tcheck=time.perf_counter();ed=np.array([exhaustive(feat[1][j],feat[0][SF])for j in check]);agreement=float(np.max(abs(ed-d[check])));assert agreement<1e-10
        restp=np.einsum('ni,nij->nj',b,S[SF[i]]);rest=np.linalg.norm(restp-T,axis=1)*1000;sigerr=[]
        for sd,td in disp:sigerr.append(np.linalg.norm(np.einsum('ni,nij->nj',b,sd[SF[i]])-td,axis=1)*1000)
        ds=np.sqrt(np.mean(np.asarray(sigerr)**2,axis=0));rec['calls'][arm]={'featureDims':feat[0].shape[1],'closestPointSec':sec,'featureDistanceP95MM':float(np.percentile(d,95)*1000),'independentExhaustiveProbeCount':len(check),'independentExhaustiveMaxDiffM':agreement,'independentProbeSec':time.perf_counter()-tcheck,'barySumMismatchMax':float(np.max(abs(b.sum(1)-1))),'baryMin':float(b.min()),'neutralRestRMSMM':float(np.sqrt(np.mean(rest*rest))),'neutralRestP95MM':float(np.percentile(rest,95)),'actualMotionSignatureRMSMM':float(np.sqrt(np.mean(ds*ds))),'leftHandMotionSignatureRMSMM':float(np.sqrt(np.mean(ds[left]*ds[left])))};pairs[arm]=(i,b)
    ai,ab=pairs['A'];bi,bb=pairs['B'];diff=(ai!=bi)|(np.max(abs(ab-bb),axis=1)>1e-6);rec['changedActualCorrespondenceV']=int(diff.sum());rec['changedLeftHandCorrespondenceV']=int(diff[left].sum());rec['changedSourceTriangleV']=int(np.sum(ai!=bi));rec['changedLeftHandSourceTriangleV']=int(np.sum(ai[left]!=bi[left]));
    # Only source native shape dP input. Target key list metadata read, actual shape arrays never read here.
    sn=source['morph_names'].tolist();tn=target['morph_names'].tolist();assert all(k in sn and k in tn for k in KEYS);V=np.asarray(models[1].array(tp['attributes']['POSITION']),float);VN=np.asarray(models[1].array(tp['attributes']['NORMAL']),float);deltas={a:{}for a in pairs};support={}
    for key in KEYS:
        j=sn.index(key);d=np.asarray(source['morphP'][j],float);assert np.isfinite(d).all()and np.array_equal(models[0].array(sp['targets'][j]['POSITION']),d[sid].astype('<f4'));u=[];rec['controls'][key]={'sourceActualNativeDeltaSHA':hasharr(d),'sourceActiveV':int(np.sum(np.linalg.norm(d,axis=1)>1e-7)),'sourceMaxMM':float(np.linalg.norm(d,axis=1).max()*1000),'perArm':{}}
        for a,(i,bary) in pairs.items():
            pd=np.einsum('ni,nij->nj',bary,d[SF[i]]);assert np.isfinite(pd).all();rows_active=np.flatnonzero(np.linalg.norm(pd,axis=1)>1e-7);u.extend(rows_active);pn=delta_normal(V,VN,tiF,pd[tid]);deltas[a][key]=(pd[tid],pn);rec['controls'][key]['perArm'][a]={'actualMappedActiveV':len(rows_active),'mapDeltaSHA':hasharr(pd),'maxMM':float(np.linalg.norm(pd,axis=1).max()*1000)}
        safe=np.unique(u);one=np.unique(TF[np.isin(TF,safe).any(1)]);support[key]=(safe,one);rec['controls'][key]['sourceDerivedSupportUnionV']=len(safe);rec['controls'][key]['sourceDerivedSupportOneRingV']=len(one)
    np.savez_compressed(ROOT/'candidate-private/associations.npz',A_tri=ai,A_bary=ab,B_tri=bi,B_bary=bb,**{key+'_'+n:v[j]for key,v in support.items()for j,n in enumerate(('support','one_ring'))});rec['privateAssociationSHA']=sha(ROOT/'candidate-private/associations.npz')
    for arm,delta in deltas.items():
        dst=ROOT/f'candidate-private/{arm}-transfer.glb';t=time.perf_counter();res=append_glb(glb[1],dst,delta);res['exportSec']=time.perf_counter()-t;cm=PosedGLB(dst);cp=cm.doc['meshes'][0]['primitives'][0];assert cp['attributes']==tp['attributes']and cp['indices']==tp['indices']and cp['targets'][:len(tp['targets'])]==tp['targets'];assert np.array_equal(cm.array(cp['attributes']['POSITION']),T[tid].astype('<f4'))
        for j,(dp,dn)in enumerate(delta.values()):assert np.array_equal(cm.array(cp['targets'][-len(KEYS)+j]['POSITION']),dp.astype('<f4'))and np.array_equal(cm.array(cp['targets'][-len(KEYS)+j]['NORMAL']),dn.astype('<f4'))
        assert cm.doc['skins']==models[1].doc['skins'] and cm.doc['nodes']==models[1].doc['nodes'] and cm.doc['animations']==models[1].doc['animations'];res['nativeOriginalAttrsIndicesRigClipsExact']=True;res['newNativeReadbackExact']=True;rec['arms'][arm]=res
    rec['actualCandidateTotalSec']=time.perf_counter()-t0;dump(ROOT/'results/candidate-freeze.json',rec);print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
