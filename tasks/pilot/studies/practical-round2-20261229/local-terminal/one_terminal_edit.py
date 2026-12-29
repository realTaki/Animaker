"""One source-qualified, physically bounded local Pilot terminal edit.
Actual source mesh native topology and everything except ten selected positions/
transported normals unchanged. X/Y untouched; source vertical geometry not fitted."""
from pathlib import Path
import sys,json,hashlib,struct,time,copy
import numpy as np
from scipy.interpolate import PchipInterpolator
R=Path(sys.argv[1]);D=Path(__file__).parent;sys.path.insert(0,str(R/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
src=(Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK'])/'stage/pilot-motion.glb');assert sha(src)=='2f42c32feb0562c929f972d9634cc75b6a90155dcb9e8071fdbaf9d7b7a571d9'
q=json.loads((D/'results/native-terminal-preflight.json').read_text());assert sha(D/'results/native-terminal-preflight.json')=='1427be370e1586e615f74017680ae621852573ac6290c59454483fb678141b7a' and q['editPreflightQualified'] and q['sampledSafePosteriorAmplitudeM']==.01025
st=time.monotonic();g=PosedGLB(src);raw=src.read_bytes();jl=struct.unpack_from('<I',raw,12)[0];off=28+jl;B=bytearray(raw[off:]);old=bytes(B);doc=copy.deepcopy(g.doc);name='Hair.TempleCurtain.R/0'
node,_,_,pr=next(v for v in g.surfaces()if v[2]==name);att=pr['attributes'];P=g.array(att['POSITION']).astype(float);N=g.array(att['NORMAL']).astype(float);UV=g.array(att['TEXCOORD_0']);F=g.triangles(name,pr);t=1-UV[:,1].astype(float)
A=q['sampledSafePosteriorAmplitudeM'];s=np.clip((t-.90)/.10,0,1);w=s**3*(10-15*s+6*s*s);ids=w>0;assert ids.sum()==10 and int(np.argmax(t))==q['nativeTerminalV']
guide=json.loads((Path(__import__('os').environ['ANIMAKE_PILOT_ROUND2_WORK'])/'stage/hair-v3.json').read_text());a=next(x for x in guide['meshes']if x['name']=='Hair.TempleCurtain.R');li=np.asarray(a['metadata']['railIndices']['left']);ri=np.asarray(a['metadata']['railIndices']['right']);assert np.array_equal(np.asarray(a['I']),F)
rowt=t[li];rowy=(P[li,1]+P[ri,1])/2;assert np.all(np.diff(rowy[12:])<0)
# Real source lower paired sections vary 0.15/0.36mm in Y; they are not exact horizontal planes.
# Preserve the chosen exact row-position transport, and rotate source authored normals
# by actual before/after incident area-normal frames (including adjacent fixed-P row).
Q=P.copy();Q[:,2]-=A*w
def incident_normals(p):
 tri=p[F];fv=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);out=np.zeros_like(p)
 for k in range(3):np.add.at(out,F[:,k],fv)
 return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1e-20)
n0=incident_normals(P);n1=incident_normals(Q.astype(np.float32).astype(float))
affected=np.isin(np.arange(len(P)),np.unique(F[ids[F].any(1)]))
a0=n0[affected];a1=n1[affected];v=np.cross(a0,a1);co=np.sum(a0*a1,axis=1);assert (co>-.9).all()
oldN=N[affected];NN=N.copy();NN[affected]=oldN+np.cross(v,oldN)+np.cross(v,np.cross(v,oldN))/(1+co)[:,None]
NN[affected]/=np.linalg.norm(NN[affected],axis=1,keepdims=True)
initialSourceNormalAgreement=float(np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',N,n0)/(np.linalg.norm(N,axis=1)+1e-20),-1,1))).max())
sourceRowYVariationM={str(float(v)):float(np.ptp(P[np.isclose(t,v,atol=1e-7),1]))for v in rowt[-3:]}
P32=P.astype(np.float32);N32=N.astype(np.float32);Q32=Q.astype(np.float32);NN32=NN.astype(np.float32)
assert np.array_equal(P32[:,:2],Q32[:,:2]);assert np.array_equal(P32[~ids],Q32[~ids]);assert np.array_equal(N32[~affected],NN32[~affected])
spans=[]
def write(idx,value):
 a=doc['accessors'][idx];v=doc['bufferViews'][a['bufferView']];o=v.get('byteOffset',0)+a.get('byteOffset',0);value=np.ascontiguousarray(value,np.float32);assert value.nbytes==v['byteLength']
 B[o:o+value.nbytes]=value.tobytes();spans.append((o,value.nbytes))
write(att['POSITION'],Q32);write(att['NORMAL'],NN32)
doc['accessors'][att['POSITION']]['min']=Q32.min(0).tolist();doc['accessors'][att['POSITION']]['max']=Q32.max(0).tolist()
mm=np.zeros(len(B),bool)
for o,n in spans:mm[o:o+n]=True
diff=np.frombuffer(old,np.uint8)!=np.frombuffer(B,np.uint8);assert not (diff&~mm).any()
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();j+=b' '*((-len(j))%4)
val=b'glTF'+struct.pack('<II',2,12+8+len(j)+8+len(B))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(B),b'BIN\0')+B
dst=D/'results/pilot-terminal-local.glb';dst.write_bytes(val);ng=PosedGLB(dst)
# Verify every actual native accessor. Other GLB metadata exact except allowed position bounds.
orig=copy.deepcopy(g.doc);orig['accessors'][att['POSITION']]['min']=doc['accessors'][att['POSITION']]['min'];orig['accessors'][att['POSITION']]['max']=doc['accessors'][att['POSITION']]['max'];assert orig==ng.doc
for idx in range(len(g.doc['accessors'])):
 if idx in (att['POSITION'],att['NORMAL']):continue
 assert np.array_equal(g.array(idx),ng.array(idx)),idx
np0=next(x for x in ng.parts()if x.name==name);p0=next(x for x in g.parts()if x.name==name)
assert np.array_equal(p0.triangles,np0.triangles) and np.max(abs(p0.points[:,:2]-np0.points[:,:2]))<1e-7
def true_norm(p):
 t=p[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);area=np.linalg.norm(n,axis=1);return n/np.maximum(area[:,None],1e-20),area
oldn,olda=true_norm(P);newn,newa=true_norm(Q32.astype(float));turn=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',oldn,newn),-1,1)))
use=ids[F].any(1);assert newa.min()>1e-12
receipt={'sourceSHA':sha(src),'candidateSHA':sha(dst),'actualTerminalProtocolSHA':sha(D/'terminal-only-protocol.md'),'actualTerminalPreflightSHA':sha(D/'results/native-terminal-preflight.json'),'modifiedPhysicalPart':name,'changedPositionRows':np.flatnonzero(np.any(P32!=Q32,1)).tolist(),'changedNormalRows':np.flatnonzero(np.any(N32!=NN32,1)).tolist(),'sameX_YExact':True,'allOtherAccessorsExact':True,'UV_I_J_W_exact':True,'samePrimitiveSkinMaterialAnimationNodeMetadata':True,'unmodifiedBINByteSpansExact':True,'differentBINBytes':int(diff.sum()),'newTerminalM':Q32[q['nativeTerminalV']].tolist(),'oldTerminalM':P32[q['nativeTerminalV']].tolist(),'posteriorShiftM':A,'trueNativeRowSupport':rowt[-3:].tolist(),'sameWholeRoleTriangles':sum(len(x.triangles)for x in ng.parts()),'sourceLowerSectionActualYVariationM':sourceRowYVariationM,'originalStoredNormalToTrueAreaNormalMaxDeg':initialSourceNormalAgreement,'actualNormalTransportOneRingV':int(affected.sum()),'actualChangedFacetCount':int(use.sum()),'actualChangedFacetMaxNormalTurnDeg':float(turn[use].max()),'actualChangedFacetNormalTurnP95Deg':float(np.quantile(turn[use],.95)),'actualMinFaceAreaTwiceM2':float(newa.min()),'runtimeSec':time.monotonic()-st,'scope':'one actual terminal restricted paired-row partial Z translation, not a true source full XYZ fit. Native Y prior, exact X and all unrelated geometry; physical candidate gates still pending.'}
(D/'results/terminal-edit-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
