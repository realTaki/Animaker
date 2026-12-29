"""Actual standard source GLB geometry-only export after isolated geometry A/B freeze."""
from pathlib import Path
import sys,copy,time
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));from source import *
D=Path(__file__).resolve().parent
def ilock(name):
 for l in (D/name).read_text().splitlines():
  h,p=l.split(maxsplit=1);assert S(D/p)==h
def norm(v):
 x=np.linalg.norm(v,axis=1);return np.divide(v,x[:,None],out=np.zeros_like(v),where=x[:,None]>1e-15)
def geometric_normals(P,F):
 T=P[F];N=norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]));out=np.zeros_like(P)
 for j in range(3):
  a=T[:,(j+1)%3]-T[:,j];b=T[:,(j+2)%3]-T[:,j];ang=np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),np.einsum('ij,ij->i',a,b))
  np.add.at(out,F[:,j],ang[:,None]*N)
 return norm(out)
def pack(d,b):
 a=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode();a+=b' '*(-len(a)%4);b+=b'\0'*(-len(b)%4)
 return struct.pack('<4sII',b'glTF',2,28+len(a)+len(b))+struct.pack('<II',len(a),0x4e4f534a)+a+struct.pack('<II',len(b),0x004e4942)+b
if __name__=='__main__':
 ilock('prereg.sha256');ilock('geometry-freeze.sha256');p,z,X,P,F,n,L,j=source();src=s61.paths('PC')['native'];doc,bb=s61.unpack(src);assert doc==p.doc
 q=np.load(D.parent/'private-source/source-lineage-and-observation.npz');a0=np.load(D/'fit-input/chart-and-anchors.npz');V=q['localToPhysical'];I=q['localF'];rim=q['localRim'];obs=q['anchorLocal'];inter=q['interiorLocal'];assert np.array_equal(I,a0['localF'])and np.array_equal(rim,a0['rimLocal'])and np.array_equal(obs,a0['anchorLocal'])
 rawP=p.array(z['pr']['attributes']['POSITION']).astype('<f4');rawN=p.array(z['pr']['attributes']['NORMAL']).astype('<f4');out={};O=D/'candidates';O.mkdir(exist_ok=False)
 selected=np.isin(z['inv'],V);move=np.isin(z['inv'],V[inter]);at=z['pr']['attributes'];pi,ni=at['POSITION'],at['NORMAL'];piV=doc['accessors'][pi]['bufferView'];niV=doc['accessors'][ni]['bufferView'];assert piV!=niV
 for arm in ('A','B'):
  t=time.perf_counter();geo=np.load(D/'fit-output'/f'{arm}-geometry.npz');xx=geo['P'];assert np.array_equal(geo['localF'],I) and np.array_equal(xx[rim],a0['rimRawBindP'])and np.array_equal(xx[obs],a0['anchorObservedRawBindP'])
  ph=X.copy();ph[V[inter]]=xx[inter].astype('<f4');rp=ph[z['inv']].astype('<f4');assert np.array_equal(rp[~move],rawP[~move])
  nn=geometric_normals(ph,F);assert np.min(np.linalg.norm(nn[V],axis=1))>.999
  rn=rawN.copy();rn[selected]=nn[z['inv'][selected]].astype('<f4');assert np.array_equal(rn[~selected],rawN[~selected])
  b=bytearray(bb);d=copy.deepcopy(doc)
  for k,v in [(piV,rp),(niV,rn)]:
   bv=d['bufferViews'][k];o=bv['byteOffset'];assert bv['byteLength']==v.nbytes;b[o:o+bv['byteLength']]=v.tobytes()
  d['accessors'][pi]['min']=rp.min(0).astype(float).tolist();d['accessors'][pi]['max']=rp.max(0).astype(float).tolist()
  f=O/f'{arm}.glb'
  with f.open('xb')as fd:fd.write(pack(d,bytes(b)))
  rd,rb=s61.unpack(f);assert rd==d
  rv=copy.deepcopy(rd);rv['accessors'][pi]=doc['accessors'][pi];assert rv==doc
  for k,v in enumerate(doc['bufferViews']):
   o=v['byteOffset'];nnn=v['byteLength']
   if k not in (piV,niV):assert rb[o:o+nnn]==bb[o:o+nnn]
  s61.inspect_layout(rd,rb)
  g=s61.PosedGLB(f);a=g.array(pi).astype('<f4');b0=g.array(ni).astype('<f4')
  assert np.array_equal(a,rp)and np.array_equal(b0,rn)and np.array_equal(g.parts()[0].triangles,z['rawI'])and np.array_equal(a[~move],rawP[~move])and np.array_equal(b0[~selected],rawN[~selected])
  for k in range(len(doc['accessors'])):
   if k not in (pi,ni):assert np.array_equal(g.array(k),p.array(k))
  zz=a[z['first']][V].astype(float);hard=np.r_[np.linalg.norm(zz[rim]-a0['rimRawBindP'],axis=1),np.linalg.norm(zz[obs]-a0['anchorObservedRawBindP'],axis=1)]*1000
  out[arm]={'originalSHA256':S(src),'candidateSHA256':S(f),'actualSourcePrimitiveFCount':len(F),'actualNativePatchFCount':len(I),'actualSourceOwnerPAndNViews':[piV,niV],'actualOriginalAllOtherRawViewBytesExact':True,'actualOriginalOtherDecodedAccessorsExact':True,'actualOriginalJSONExactExceptPositionBounds':True,'actualNativeOutsidePExact':True,'actualNativeOutsideNExact':True,'actualExactRimRawP':np.array_equal(a[z['first']][V[rim]],rawP[z['first']][V[rim]]),'actualSelectedRawPositionRows':int(move.sum()),'actualChangedRawPCount':int(np.any(a!=rawP,axis=1).sum()),'actualChangedRawNCount':int(np.any(b0!=rawN,axis=1).sum()),'actualHardConstraintRawMaxMm':float(hard.max()),'actualGeometryFloat32MaxEncodeErrorMm':float(np.linalg.norm(zz-xx,axis=1).max()*1000),'actualPHash':digest(a),'actualNHash':digest(b0),'actualWallSeconds':time.perf_counter()-t}
  print(arm,out[arm],flush=True)
 dump(D/'candidate-receipt.json',{'geometryFreezeSHA256':S(D/'geometry-freeze.sha256'),'preregSHA256':S(D/'prereg.sha256'),'arms':out})
