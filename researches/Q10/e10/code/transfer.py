"""Actual source geometry-only selected control normal transport; never calls the selected author normal reader."""
from source import *
from posed_glb import PosedGLB
import time

def export(dst,P,F,N0,UV,ids,dp,dn):
    # Raw owner channel makes expanded corners exactly traceable to original directed source triangles.
    vertex=P[F].reshape(-1,3).astype('<f4');normal=N0.reshape(-1,3).astype('<f4');uv=UV.reshape(-1,2).astype('<f4');owners=ids[F].ravel().astype('<u2');I=np.arange(len(vertex),dtype='<u2').reshape(-1,3)
    assert owners.max()<65535 and len(vertex)<65535
    b=bytearray();views=[];acc=[]
    def put(x,ct,typ,target=34962,bounds=False):
        x=np.ascontiguousarray(x);b.extend(b'\0'*((-len(b))%4));off=len(b);b.extend(x.tobytes());v=len(views);views.append({'buffer':0,'byteOffset':off,'byteLength':x.nbytes,'target':target});a=len(acc);rec={'bufferView':v,'byteOffset':0,'componentType':ct,'count':len(x),'type':typ}
        if bounds:rec.update({'min':x.min(0).tolist(),'max':x.max(0).tolist()})
        acc.append(rec);return a
    at={'POSITION':put(vertex,5126,'VEC3',bounds=True),'NORMAL':put(normal,5126,'VEC3'),'TEXCOORD_0':put(uv,5126,'VEC2'),'_SOURCE_VERTEX_ID':put(owners,5123,'SCALAR')};ix=put(I.ravel(),5123,'SCALAR',34963);target=[]
    for k in KEYS:
        target.append({'POSITION':put(dp[k][F].reshape(-1,3).astype('<f4'),5126,'VEC3',bounds=True),'NORMAL':put(dn[k].reshape(-1,3).astype('<f4'),5126,'VEC3')})
    doc={'asset':{'version':'2.0','generator':'Animake actual source normal transport diagnostic'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':'Original main skin (per corner)'}],'meshes':[{'primitives':[{'attributes':at,'indices':ix,'material':0,'mode':4,'targets':target}], 'weights':[0.]*len(KEYS),'extras':{'targetNames':list(KEYS)}}],'materials':[{'name':'Neutral diagnostic only','doubleSided':True,'pbrMetallicRoughness':{'baseColorFactor':[.9,.85,.8,1.],'roughnessFactor':1.,'metallicFactor':0.}}],'buffers':[{'byteLength':len(b)}],'bufferViews':views,'accessors':acc};j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*((-len(j))%4);b.extend(b'\0'*((-len(b))%4));dst.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b)
    m=PosedGLB(dst);pr=m.doc['meshes'][0]['primitives'][0];aa=pr['attributes'];assert np.array_equal(m.array(aa['POSITION']),vertex)and np.array_equal(m.array(aa['NORMAL']),normal)and np.array_equal(m.array(aa['TEXCOORD_0']),uv)and np.array_equal(m.array(aa['_SOURCE_VERTEX_ID']).ravel(),owners)and np.array_equal(m.array(pr['indices']).reshape(-1,3),I);assert m.doc['meshes'][0]['extras']['targetNames']==list(KEYS)
    for j,k in enumerate(KEYS):assert np.array_equal(m.array(pr['targets'][j]['POSITION']),dp[k][F].reshape(-1,3).astype('<f4'))and np.array_equal(m.array(pr['targets'][j]['NORMAL']),dn[k].reshape(-1,3).astype('<f4'))
    return {'sha256':sha(dst),'nativeRawCorners':len(vertex),'nativeTriangleCount':len(F),'sourceOriginalUnderlyingV':len(P),'nativeRestP_SHA':hasharr(vertex),'nativeRestNormal_SHA':hasharr(normal),'nativeOriginalCornerUV_SHA':hasharr(uv),'sourceIndicesOwnerSHA':hasharr(owners),'nativePIMorphNormalReadbackExact':True,'nativeStandardTargets':list(KEYS)}

def main():
    t0=time.perf_counter();assert sha(ROOT/'protocol.md')==(ROOT/'protocol.sha256').read_text().split()[0];assert sha(ROOT/'neutral-qualification.json')=='ecd3e3379d827534e5806c8e1bf22692eae2ebeb897e1f49ecd9534dc713c418';raw=raw_source();P,F,N,UV,ids,dp,c=topology(raw);g0,mag0,face0=geometric_normals(P,F);out={a:{}for a in 'AB'};controls={};supports={}
    for k in KEYS:
        t1=time.perf_counter();g1,mag1,faces=geometric_normals(P+dp[k],F);v=np.cross(g0,g1);dot=np.einsum('ni,ni->n',g0,g1);valid=(mag0>1e-12)&(mag1>1e-12)&(1+dot>1e-8);Nbase=N.copy();nv=v[F];co=dot[F];den=1+co;rawA=Nbase+(g1-g0)[F];goodA=np.linalg.norm(rawA,axis=-1)>1e-12;cross=np.cross(nv,Nbase);rawB=Nbase+cross+np.divide(np.cross(nv,cross),den[:,:,None],out=np.zeros_like(cross),where=den[:,:,None]>1e-8);goodB=np.linalg.norm(rawB,axis=-1)>1e-12;validC=valid[F]&goodA&goodB;A=np.where(validC[:,:,None],unit(rawA),Nbase);B=np.where(validC[:,:,None],unit(rawB),Nbase);assert np.isfinite(A).all()and np.isfinite(B).all();assert max(np.max(abs(np.linalg.norm(x,axis=-1)-1))for x in (A,B))<1e-10
        out['A'][k]=A-Nbase;out['B'][k]=B-Nbase;active=np.where(np.linalg.norm(dp[k],axis=1)>1e-7)[0];one=np.unique(F[np.isin(F,active).any(1)]);supports[k]=one;controls[k]={'actualInputSourcePDeltaSHA':hasharr(dp[k]),'sourcePActiveV':len(active),'sourceSupportOneRingV':len(one),'rawCorners':int(F.size),'invalidGeomOrAntipodalV':int((~valid).sum()),'sourceIndependentCommonFallbackCorners':int((~validC).sum()),'actualInputGeometryDegenerateEndpointCount':int(np.sum(np.linalg.norm(faces,axis=1)<1e-12)),'actualCandidatePerControlSec':time.perf_counter()-t1,'predictedCornerDeltaSHA':{a:hasharr(z[k])for a,z in out.items()}}
    rec={'protocolSHA':sha(ROOT/'protocol.md'),'sourceNeutralQualificationSHA':sha(ROOT/'neutral-qualification.json'),'sourceFBXSHA':FPIN,'sourceCornerN0SHA':hasharr(N),'sourceP_SHA':hasharr(P),'sourceI_SHA':hasharr(F),'sourceCornerUVSHA':hasharr(UV),'actualSourceNativePInput':controls,'selectedSourceAuthorNormalDirectionsReadInCandidateStage':False,'arms':{},'geometryFloat32RestMaxMM':float(np.max(np.linalg.norm(P-P.astype('<f4'),axis=1))*1000),'shapeDeltaFloat32MaxMM':max(float(np.max(np.linalg.norm(v-v.astype('<f4'),axis=1))*1000)for v in dp.values())}
    for a,d in out.items():
        t=time.perf_counter();dst=ROOT/f'candidate-private/{a}-native-normal.glb';x=export(dst,P,F,N,UV,ids,dp,d);x['actualExportAndReadbackSec']=time.perf_counter()-t;rec['arms'][a]=x
    assert rec['arms']['A']['nativeRestP_SHA']==rec['arms']['B']['nativeRestP_SHA']and rec['arms']['A']['nativeRestNormal_SHA']==rec['arms']['B']['nativeRestNormal_SHA']and rec['arms']['A']['sourceIndicesOwnerSHA']==rec['arms']['B']['sourceIndicesOwnerSHA'];np.savez_compressed(ROOT/'candidate-private/source-support-only.npz',**supports);rec['supportOnlySHA']=sha(ROOT/'candidate-private/source-support-only.npz');rec['actualSourceOnlyCandidateSec']=time.perf_counter()-t0;dump(ROOT/'results/candidate-freeze.json',rec);print(json.dumps(rec,indent=2))
if __name__=='__main__':main()
