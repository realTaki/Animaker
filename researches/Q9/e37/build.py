"""One source-native exact retained-vertex paired wall LOD for each frozen arm."""
from source import *
from select_stations import station_indices
from glb import refs,write
from copy import deepcopy
import time
def build(g,p,mode,out):
 d=deepcopy(g.doc);payload={i:g.view(i)for i in range(len(d['bufferViews']))};oldattr=set();receipts={}
 def append(desc,template,x):
  x=np.ascontiguousarray(x);b=deepcopy(template);b.pop('byteOffset',None);b.pop('byteStride',None);b['byteLength']=x.nbytes;k=len(d['bufferViews']);d['bufferViews'].append(b);payload[k]=x.tobytes()
  a=deepcopy(desc);a.pop('byteOffset',None);a['bufferView']=k;a['count']=len(x)
  if 'min'in a:a['min']=x.min(0).tolist()
  if 'max'in a:a['max']=x.max(0).tolist()
  i=len(d['accessors']);d['accessors'].append(a);return i
 for side in SIDES:
  z=native_part(g,p,side);q=exact_source_grid(z);P=z['P'][:2*K].reshape(2,M+1,W,3);Wj=z['W'][:2*K].reshape(2,M+1,W,-1)
  rows=station_indices(P,Wj,1,NEWM,mode);cols=station_indices(P,Wj,2,NEWN,mode)
  front=(rows[:,None]*W+cols[None,:]).ravel();back=front+K
  # Original source paired copies retained, original closure uses reversed
  # angular order at low and ascending angular order at high.
  low=2*K+np.stack([2*(N-cols[::-1]),2*(N-cols[::-1])+1],axis=-1).ravel()
  high=2*K+2*W+np.stack([2*cols,2*cols+1],axis=-1).ravel()
  keep=np.concatenate([front,back,low,high])
  k=len(front);ff=grid_faces(NEWN,NEWM);inner=ff[:,[0,2,1]]+k
  rim=[]
  for j in range(2):
   base=2*k+j*2*(NEWN+1);pat=np.array(q['actualNativeRimPattern'][j])
   for i in range(NEWN):rim.extend((base+2*i+pat).tolist())
  F=np.concatenate([ff,inner,np.asarray(rim)],axis=0)
  assert len(F)==2600 and len(keep)==1458 and F.max()<len(keep)
  mesh=d['meshes'][z['mesh']]['primitives'][0];a=mesh['attributes'];assert set(a)==set(z['raw'])
  for key in a:
   j=a[key];oldattr.add(j);desc=d['accessors'][j];a[key]=append(desc,d['bufferViews'][desc['bufferView']],z['raw'][key][keep])
  j=mesh['indices'];oldattr.add(j);desc=d['accessors'][j];fm=F.astype(g.array(z['primitive']['indices']).dtype).reshape(-1,1)
  mesh['indices']=append(desc,d['bufferViews'][desc['bufferView']],fm)
  mesh['extras']['outerCount']=int(len(ff)*3)
  assert np.array_equal(g.array(z['primitive']['indices']).reshape(-1,3),z['F'])
  receipts[side]={'actualNode':z['node'],'actualOriginalMesh':z['mesh'],'actualOriginalT':len(z['F']),'actualNewT':len(F),'actualOriginalRawV':len(z['P']),'actualNewRawV':len(keep),'actualOriginalRowsSelected':rows.tolist(),'actualOriginalColsSelected':cols.tolist(),'actualRetainedNativeRawIDs':keep.tolist(),'actualNewOuterCount':len(ff)*3,'actualExactRetainedSourceFaceNormalsAndWeights':True,'actualRestWeldTopology':weld_exact(z['P'][keep],F)}
 # Remove only known old payloads unreferenced after the two native primitive remaps.
 used={o[v]for o,v in refs(d)};drop=oldattr-used;aa=d['accessors'];keep=[i for i in range(len(aa))if i not in drop];amap={v:i for i,v in enumerate(keep)}
 for o,v in refs(d):o[v]=amap[o[v]]
 d['accessors']=[aa[i]for i in keep]
 drops={aa[i]['bufferView']for i in drop}-({a['bufferView']for a in d['accessors']}|{x['bufferView']for x in d.get('images',[])})
 bv=d['bufferViews'];vv=[i for i in range(len(bv))if i not in drops];vm={j:i for i,j in enumerate(vv)}
 for a in d['accessors']:a['bufferView']=vm[a['bufferView']]
 for z in d.get('images',[]):z['bufferView']=vm[z['bufferView']]
 buf=bytearray();d['bufferViews']=[]
 for j in vv:
  buf.extend(b'\0'*((-len(buf))%4));b=deepcopy(bv[j]);b['byteOffset']=len(buf);buf.extend(payload[j]);d['bufferViews'].append(b)
 write(out,d,bytes(buf));return receipts
if __name__=='__main__':
 for line in (D/'prereg.sha256').read_text().splitlines():
  h,p=line.split(maxsplit=1);assert S(D/p.strip())==h
 g,p=load();O=D/'candidates';O.mkdir(exist_ok=False);out={}
 for mode in ['A','B']:
  t=time.monotonic();f=O/(mode+'.glb');x=build(g,p,mode,f)
  out[mode]={'actualCandidateSHA256':S(f),'actualCandidateFileBytes':f.stat().st_size,'actualNativeBoots':x,'actualBuildSeconds':time.monotonic()-t};print(mode,{k:{a:v for a,v in z.items()if a!='actualRetainedNativeRawIDs'}for k,z in x.items()},flush=True)
 (D/'candidate-receipt.json').write_text(json.dumps({'actualSourceSHA256':S(SRC),'actualSourceFileBytes':SRC.stat().st_size,'actualPreregSHA256':S(D/'prereg.sha256'),'arms':out},indent=2)+'\n')
