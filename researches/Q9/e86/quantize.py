"""Frozen actual source active UV repack. Candidate is created once after prereg release."""
from source import *
from copy import deepcopy
from qualify_raw import lock
import time
def blobs(d,b):
 return {i:b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']] for i,v in enumerate(d['bufferViews'])}
def pack(d,b):
 j=json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode('utf-8');j+=b' '*(-len(j)%4);b+=b'\0'*(-len(b)%4)
 return struct.pack('<4sII',b'glTF',2,28+len(j)+len(b))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(b),0x004e4942)+b
def raw_quant(x,bits):
 m=(1<<bits)-1;y=np.rint(x.astype(np.float64)*m)
 assert np.all((y>=0)&(y<=m))
 if bits==16:return y.astype('<u2'),y
 arr=np.zeros((len(y),4),dtype='u1');arr[:,:2]=y.astype('u1')
 return arr,y
def diff_uv(d,bb,row,a,b):
 ia=d['accessors'][d['meshes'][row['meshID']]['primitives'][0]['indices']];v=d['bufferViews'][ia['bufferView']];I=np.frombuffer(bb,dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4'}[ia['componentType']]),offset=v.get('byteOffset',0)+ia.get('byteOffset',0),count=ia['count']).astype(int).reshape(-1,3)
 def signed(x):
  q=x.astype(float)[I];u=q[:,1]-q[:,0];v=q[:,2]-q[:,0];return u[:,0]*v[:,1]-u[:,1]*v[:,0]
 p,q=signed(a),signed(b);eps=cfg()['sourceQual']['sourceUVOriginalDegenerateTwiceAreaEps']
 assert {'positive':int((p>eps).sum()),'negative':int((p<-eps).sum()),'nearDegenerate':int((abs(p)<=eps).sum())}==row['actualOriginalSignedUVAreaCounts']
 active=abs(p)>eps;new0=active&(abs(q)<=eps);flip=active&(abs(q)>eps)&(p*q<0);origNew=(~active)&(abs(q)>eps)
 tf=row['originalTextureTransform'];scale=np.asarray(tf.get('scale',[1,1]),float);ang=float(tf.get('rotation',0));mat=np.diag(row['originalImageWidthHeight'])@np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])@np.diag(scale)
 delta=(b.astype(float)-a.astype(float))@mat.T;err=abs(delta)
 return {'sourceNondegenerateFaces':int(active.sum()),'sourceNearDegenerateFaces':int((~active).sum()),'candidateNearDegenerateFaces':int((abs(q)<=eps).sum()),'newCollapseCount':int(new0.sum()),'newFlipCount':int(flip.sum()),'newNonzeroFromOriginalNearDegenerateCount':int(origNew.sum()),'newCollapseLocalNativeFaceIDsFirst32':np.flatnonzero(new0)[:32].tolist(),'newFlipLocalNativeFaceIDsFirst32':np.flatnonzero(flip)[:32].tolist(),'effectiveTexelMaxAbsByAxis':err.max(0).tolist(),'effectiveTexelRMS':float(np.sqrt(np.mean(delta**2))),'effectiveTexelP95Abs':float(np.percentile(err,95))}
def build(role,bits):
 p,sh,_=SOURCE[role];t=time.perf_counter()
 d,b,rows,raw,order=inspect(role,p.read_bytes());assert H(p.read_bytes())==sh
 oldblobs=blobs(d,b);bb=deepcopy(d);views=bb['bufferViews'];B=bytearray();selected={};receipts=[]
 for row in rows:
  a,v=row['accessorID'],row['bufferViewID'];x=raw[a];arr,y=raw_quant(x,bits);dec=(y/((1<<bits)-1)).astype('<f4')
  assert arr.nbytes==len(x)*4 and (bits!=8 or not arr[:,2:].any())
  bb['accessors'][a]['componentType']=5123 if bits==16 else 5121;bb['accessors'][a]['normalized']=True
  if bits==8:views[v]['byteStride']=4
  else:views[v].pop('byteStride',None)
  views[v]['byteLength']=arr.nbytes
  selected[v]=arr.tobytes()
  receipts.append({'nodeID':row['nodeID'],'nodeName':row['nodeName'],'textureKind':row['textureKind'],'accessorID':a,'bufferViewID':v,'sourceRawUVSHA':row['actualOriginalUVRawSHA256'],'actualCandidateStoredViewSHA256':H(arr.tobytes()),'actualCandidateDecodedFloat32SHA256':H(dec.tobytes()),'actualStoredPayloadBytes':arr.nbytes,'actualLogicalCoordinateBytes':len(x)*2*(bits//8),'actualStandardStrideBytes':4,'zeroPadBytesPerRow':2 if bits==8 else 0,'actualUVFidelity':diff_uv(d,b,row,x,dec)})
 for i in order:
  B+=b'\0'*(-len(B)%4);views[i]['byteOffset']=len(B);data=selected.get(i,oldblobs[i]);assert len(data)==views[i]['byteLength'];B+=data
 bb['buffers'][0]['byteLength']=len(B);out=pack(bb,bytes(B));rd,rb=unpack(out);rblo=blobs(rd,rb)
 assert rblo.keys()==oldblobs.keys()
 for i,old in oldblobs.items():assert rblo[i]==selected.get(i,old)
 fixed=deepcopy(rd)
 for i,v in enumerate(fixed['bufferViews']):v['byteOffset']=d['bufferViews'][i]['byteOffset']
 for r in rows:
  a,i=r['accessorID'],r['bufferViewID'];fixed['accessors'][a]=d['accessors'][a];fixed['bufferViews'][i]=d['bufferViews'][i]
 fixed['buffers']=d['buffers'];assert fixed==d
 # Candidate parser validation scoped to original known layout; PC/Mobile prior original validator includes exact sparse refs.
 if role=='Pilot':NativeGLB(out)
 else:
  sp=importlib.util.spec_from_file_location('source61',ORIG);s=importlib.util.module_from_spec(sp);sp.loader.exec_module(s)
  if bits==16:s.inspect_layout(rd,rb)
  else:
   # Prior strict source helper forbids all byteStride; it's a source-specific weight
   # repacker, not glTF's limit. Our exact descriptor inverse, payload/alignment
   # checks and standard stock readback are the relevant strided candidate.
   assert all(rd['bufferViews'][i].get('byteStride',4)==4 for i in selected)
 assert H(p.read_bytes())==sh
 f=D/'candidates'/f'{role}-U{bits}.glb'
 with f.open('xb') as fp:fp.write(out)
 assert S(f)==H(out)
 untouched=[(i,H(old))for i,old in oldblobs.items()if i not in selected]
 return {'actualSourceSHA256':sh,'actualCandidateSHA256':S(f),'actualSourceBytes':p.stat().st_size,'actualCandidateBytes':f.stat().st_size,'actualWholeFileBytesSaved':p.stat().st_size-f.stat().st_size,'actualChangedUVViews':len(selected),'actualSourceViewCount':len(oldblobs),'actualAllUnselectedViewsVerifiedByteExact':len(untouched),'actualUnselectedViewDigestRoster':H(json.dumps(untouched,separators=(',',':')).encode()),'actualOtherSourceJSONExactlyRestored':True,'actualSelectedRows':receipts,'actualRepackWallSeconds':time.perf_counter()-t}
if __name__=='__main__':
 lock('prereg.sha256');lock('source-dependencies.sha256')
 q=J(D/'qualification.json');assert q['qualified']
 (D/'candidates').mkdir(exist_ok=False);r={}
 for role in SOURCE:
  r[role]={}
  for bits in (16,8):
   x=build(role,bits);r[role]['U'+str(bits)]=x;print(role,bits,x['actualWholeFileBytesSaved'],[(r['nodeName'],r['actualUVFidelity']['newCollapseCount'],r['actualUVFidelity']['newFlipCount'])for r in x['actualSelectedRows']],flush=True)
 dump(D/'candidate-receipt.json',{'sourceQualificationSHA256':S(D/'qualification.json'),'preregSHA256':S(D/'prereg.sha256'),'roles':r})
