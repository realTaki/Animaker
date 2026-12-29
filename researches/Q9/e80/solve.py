"""One fixed layout solve per actual chart/arm. No source geometry/metadata changes."""
from source import *
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import struct,time
C=cfg();G=J(D/'gates.json')
def lock(n):
 for l in (D/n).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
def static_export(path,x,uv,role,arm,material):
 # Exact extracted original source chart P/I/N/C; isolated static preview,
 # not a full source mesh/skin rig/UV atlas and not proposed role replacement.
 P=x['P'];I=x['I'];N=x['originalN'];C0=x['originalC'];assert P.dtype==N.dtype==C0.dtype==np.dtype('<f4') and uv.dtype==np.dtype('<f4')and I.max()<65535
 d={'asset':{'version':'2.0','generator':'Animake known-source UV chart diagnostic Q9/e80'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'name':role+'_'+arm,'mesh':0}],'meshes':[],'materials':[material],'buffers':[{'byteLength':0}],'bufferViews':[],'accessors':[]}
 buf=bytearray()
 def add(a,typ,ct,target):
  buf.extend(bytes((-len(buf))%4));o=len(buf);buf.extend(a.tobytes());v={'buffer':0,'byteOffset':o,'byteLength':a.nbytes,'target':target};vi=len(d['bufferViews']);d['bufferViews'].append(v)
  a0=a.reshape(len(a),-1);z={'bufferView':vi,'componentType':ct,'count':len(a),'type':typ,'min':a0.min(0).tolist(),'max':a0.max(0).tolist()};ai=len(d['accessors']);d['accessors'].append(z);return ai
 att={'POSITION':add(P,'VEC3',5126,34962),'NORMAL':add(N,'VEC3',5126,34962),'COLOR_0':add(C0,'VEC3',5126,34962),'TEXCOORD_0':add(uv,'VEC2',5126,34962)}
 ia=add(I.astype('<u2').reshape(-1,1),'SCALAR',5123,34963);d['meshes']=[{'name':role+'_'+arm,'primitives':[{'attributes':att,'indices':ia,'mode':4,'material':0}]}];d['buffers'][0]['byteLength']=len(buf);js=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);buf.extend(bytes((-len(buf))%4))
 total=28+len(js)+len(buf)
 with path.open('xb')as f:f.write(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
def solve(role,arm,x,material):
 t=time.perf_counter();n=len(x['P']);inter=x['interior'];loop=x['loop'];buv=x['buv']
 val=x['weightsData'].copy()if arm=='B'else np.ones_like(x['weightsData']);W=sp.csr_matrix((val,x['weightsIndices'],x['weightsIndptr']),shape=(n,n));normal=np.asarray(W.sum(1)).ravel();assert np.all(normal>0);H0=sp.eye(n,format='csr')-sp.diags(1/normal)@W
 M=H0[inter][:,inter].tocsc();rhs=-(H0[inter][:,loop]@buv);s=time.perf_counter();F=splu(M,permc_spec='COLAMD',diag_pivot_thresh=1.0);u=F.solve(rhs);st=time.perf_counter()-s
 UV=np.empty((n,2));UV[loop]=buv;UV[inter]=u;assert np.isfinite(UV).all();res=float(np.max(np.abs(M@u-rhs)));V=UV.astype('<f4');r32=float(np.max(np.abs(M@V[inter].astype(float)+H0[inter][:,loop]@V[loop].astype(float))))
 o=D/'private-candidate-uv'/f'{role}-{arm}.npz';np.savez_compressed(o,uv64=UV,uv32=V);p=D/'candidates'/f'{role}-{arm}.glb';static_export(p,x,V,role,arm,material);elapsed=time.perf_counter()-t
 return {'actualArm':arm,'actualSourceChart':role,'actualCandidateStaticGLBSHA256':S(p),'actualCandidateUVFloat32SHA256':digest(V),'actualPrivateCandidateUVSHA256':S(o),'actualCandidateSourcePHash':digest(x['P']),'actualSourceOriginalMappedFaceHash':digest(x['sourceVertexIDs'][x['I']].astype('<i8')),'actualExactFixedBoundaryResidualFloat64':float(np.max(np.abs(UV[loop]-buv))),'actualFixedBoundaryFloat32MaxCoordinateError':float(np.max(np.abs(V[loop]-buv))),'actualLinearSystemMaxResidualFloat64':res,'actualNativeFloat32ResidualDescriptive':r32,'actualSolveWallSeconds':st,'actualSolveAndExportWallSeconds':elapsed,'actualMatrixRows':M.shape[0],'actualNonzeroCount':M.nnz,'actualLUFactorNonzeroCount':F.L.nnz+F.U.nnz,'actualStaticChartOnly':'Original source chart geometry P/I/N/C and UV only; no whole mesh or native skin/morph/animation export.'}
if __name__=='__main__':
 for n in ('qualification-lock.sha256','prereg.sha256'):lock(n)
 q=J(D/'qualification.json');assert q['qualified']
 (D/'private-candidate-uv').mkdir(exist_ok=False);(D/'candidates').mkdir(exist_ok=False);r={}
 for c in C['charts']:
  role=c['id'];p=D/'private-source'/f'{role}.npz';assert S(p)==q['roles'][role]['actualPrivateChartInputSHA256'];x=np.load(p);r[role]={}
  for a in 'AB':r[role][a]=solve(role,a,x,q['actualOriginalUntexturedMaterial']);print(role,a,r[role][a],flush=True)
 dump(D/'candidate-receipt.json',{'scope':'Four single fixed sparse direct UV solves actual known native disk charts, same exact circle boundary and source P/I; actual static chart-only GLB UV Float32, source original head unmodified. No source artist texture mapping, rig export or complete atlas.','actualPreregSHA256':S(D/'prereg.sha256'),'roles':r})
