"""Evaluate frozen real native/stock outputs; no geometric fitting."""
from pathlib import Path
import argparse,hashlib,json,struct,io,collections
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from run_native import read
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
P=Path(__file__).resolve().parent
def glb(p):
 j,b=read(p)
 def view(k,dtype,count,component,off=0,stride=None):
  v=j['bufferViews'][k];s=np.dtype(dtype).itemsize
  return np.ndarray((count,component),dtype=dtype,buffer=b,offset=v.get('byteOffset',0)+off,strides=(stride or v.get('byteStride',component*s),s)).copy()
 def arr(i):
  a=j['accessors'][i];typ={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']];c={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT2':4,'MAT3':9,'MAT4':16}[a['type']]
  z=view(a['bufferView'],typ,a['count'],c,a.get('byteOffset',0)) if 'bufferView'in a else np.zeros((a['count'],c),typ)
  if 'sparse'in a:
   s=a['sparse'];si=s['indices'];sv=s['values'];ind=view(si['bufferView'],{5121:'u1',5123:'<u2',5125:'<u4'}[si['componentType']],s['count'],1,si.get('byteOffset',0)).ravel();z[ind]=view(sv['bufferView'],typ,s['count'],c,sv.get('byteOffset',0))
  return z
 def image(i):
  v=j['bufferViews'][j['images'][i]['bufferView']];s=v.get('byteOffset',0);return np.asarray(Image.open(io.BytesIO(b[s:s+v['byteLength']])).convert('RGBA'))
 return j,b,arr,image
def world(j):
 parents={v:k for k,n in enumerate(j['nodes']) for v in n.get('children',[])};m={}
 def calc(i):
  if i in m:return m[i]
  n=j['nodes'][i]
  if 'matrix'in n:a=np.asarray(n['matrix']).reshape(4,4).T
  else:
   a=np.eye(4);a[:3,:3]=Rotation.from_quat(n.get('rotation',[0,0,0,1])).as_matrix()*np.asarray(n.get('scale',[1,1,1]));a[:3,3]=n.get('translation',[0,0,0])
  m[i]=calc(parents[i])@a if i in parents else a;return m[i]
 for i in range(len(j['nodes'])):calc(i)
 return m
def export_direct(p,q):
 A,_,a,ia=glb(p);B,_,b,ib=glb(q)
 groups=['meshes','nodes','scenes','scene','materials','textures','samplers','skins','animations','extensionsUsed','extensionsRequired']
 equal={k:A.get(k)==B.get(k) for k in groups}
 na=len(A['accessors']);nb=len(B['accessors']);count=0;changed=[]
 for i in range(min(na,nb)):
  x,y=A['accessors'][i],B['accessors'][i];e=all(x.get(k)==y.get(k) for k in ['componentType','type','count','normalized'])and np.array_equal(a(i),b(i));count+=e
  if not e:changed.append(i)
 ie=[np.array_equal(ia(i),ib(i)) for i in range(min(len(A.get('images',[])),len(B.get('images',[]))))]
 return {'sourceSha256':sha(p),'outputSha256':sha(q),'inputBytes':p.stat().st_size,'outputBytes':q.stat().st_size,'accessorsInput':na,'accessorsOutput':nb,'exactDecodedAccessorCount':int(count),'changedAccessorIds':changed,'groupsExact':equal,'imagePixelsExact':ie,'imageCounts':[len(A.get('images',[])),len(B.get('images',[]))],'skins':len(A.get('skins',[])),'animations':len(A.get('animations',[])),'allExact':na==nb==count and all(equal.values())and all(ie) and len(A.get('images',[]))==len(B.get('images',[]))}
def export_proxy(p,q):
 A,_,a,ia=glb(p);B,_,b,ib=glb(q);wa=world(A);wb=world(B);bn={n.get('name'):i for i,n in enumerate(B['nodes']) if 'mesh'in n};row=[]
 for i,n in enumerate(A['nodes']):
  if 'mesh'not in n:continue
  j=bn[n['name']];x=A['meshes'][n['mesh']]['primitives'];y=B['meshes'][B['nodes'][j]['mesh']]['primitives'];assert len(x)==len(y)
  ex=[]
  for v,w in zip(x,y):
   keys=v['attributes'];ex.append({'attributeKeysExact':set(keys)==set(w['attributes']),'attributesExact':all(np.array_equal(a(t),b(w['attributes'][k]))for k,t in keys.items()),'indexExact':np.array_equal(a(v['indices']),b(w['indices'])),'materialExact':A['materials'][v['material']]==B['materials'][w['material']]})
  row.append({'name':n['name'],'worldMatrixMaxAbs':float(np.abs(wa[i]-wb[j]).max()),'primitives':ex})
 return {'nodes':row,'allWorldAndAttributesExact':all(x['worldMatrixMaxAbs']==0 and all(all(v.values())for v in x['primitives'])for x in row),'imagePixelsExact':[np.array_equal(ia(i),ib(i))for i in range(len(A['images']))],'sourceSha256':sha(p),'outputSha256':sha(q),'addedCameras':len(B.get('cameras',[]))}
def iou(a,b):return float(np.sum(a&b)/np.sum(a|b))
def contours(a,b):
 xy=lambda m:np.column_stack(np.where(m&~binary_erosion(m)))
 aa,bb=xy(a),xy(b);d=np.r_[cKDTree(aa).query(bb)[0],cKDTree(bb).query(aa)[0]]
 return dict(mean=float(d.mean()),p95=float(np.percentile(d,95)),max=float(d.max()))
def read_img(p):return np.asarray(Image.open(p).convert('RGB')).astype(np.int16)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--head',type=Path,required=True);ap.add_argument('--rig',type=Path,required=True);ap.add_argument('--bad',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--qa',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 cfg=json.loads((P/'config.json').read_text());out=a.out;cams=json.loads((out/'cameras.json').read_text())
 stock=read_img(out/'stock.png');repeat=read_img(out/'stock-repeat.png');W,H=280,350;assert stock.shape==(4*H,8*W,3)
 rows=[]
 for i,c in enumerate(cams):
  native={mode:read_img(out/f'{i:02d}-{mode}.png') for mode in ['color','clay','mask']}
  A=stock[2*H:3*H,i*W:(i+1)*W,0]>=128;R,G,B=np.moveaxis(native['mask'],-1,0);C=(R-G>=76)&(R-B>=76);assert A.sum()>100 and C.sum()>100
  reg=dict(camera=c,stockPixels=int(A.sum()),nativePixels=int(C.sum()),fixedIoU=iou(A,C),contour=contours(A,C))
  # Native and stock masks are actual rendered pixels; no recenter/scale.
  inner=binary_erosion(A&C,iterations=2)
  for k,m in enumerate(['color','clay']):
   sb=stock[k*H:(k+1)*H,i*W:(i+1)*W];err=np.abs(sb[inner]-native[m][inner]);reg[m]={'MAE255':float(err.mean()),'p95':float(np.percentile(err,95)),'max':int(err.max()),'N':int(inner.sum())}
  x=stock[:H,i*W:(i+1)*W];y=stock[3*H:4*H,i*W:(i+1)*W];reg['stockDirectExportImageExact']=bool(np.array_equal(x,y));reg['stockDirectExportImageMAE255']=float(np.abs(x-y).mean())
  if c['frame'] is not None:
   src=read_img(a.source/f"base-source-mask-f{c['frame']}.png");s=src[:,:,0]>127;lim=cfg['sourceRoiYExclusive'];reg['sourceStockIoU']=iou(s[:lim],A[:lim]);reg['sourceNativeIoU']=iou(s[:lim],C[:lim])
  rows.append(reg)
  Image.fromarray(A.astype(np.uint8)*255).save(out/f'{i:02d}-stock-mask.png')
  Image.fromarray(C.astype(np.uint8)*255).save(out/f'{i:02d}-native-mask.png')
  print(i,reg['fixedIoU'],reg['contour']['p95'],reg['color']['MAE255'],reg['clay']['MAE255'],flush=True)
 gate=cfg['geometryGate'];rgb=cfg['rgbGate']
 G={'cameraFixedCoverage':all(x['fixedIoU']>=gate['minIoU'] and x['contour']['p95']<=gate['maxBidirectionalContourP95Px'] for x in rows),'sourceIouAgreement':all(abs(x['sourceStockIoU']-x['sourceNativeIoU'])<=gate['maxSourceIouDifference']for x in rows if 'sourceStockIoU'in x)}
 for k in ['color','clay']:G[k+'AppearanceParity']=all(x[k]['MAE255']<=rgb['maxEachInteriorMae255'] and x[k]['p95']<=rgb['maxEachP95']for x in rows)
 repeat_native={m:sha(out/f"02-{m}.png")==sha(out/f"02-{m}-repeat.png") for m in cfg['repeat']['modes']};G['nativeRepeatExact']=all(repeat_native.values())
 # Verify actual readback of rig/face, ordinary stock loader and native exports.
 ex={'head':export_direct(a.head,out/'head-direct-export.glb'),'proxy':export_proxy(a.head,out/'head-proxy-export.glb')}
 if (out/'rig-direct-export.glb').exists():ex['rig']=export_direct(a.rig,out/'rig-direct-export.glb')
 for label in ['head','rig']:
  p=out/f'stock-{label}-readback.json'
  if p.exists():
   x=json.loads(p.read_text());ex[label]['stockLoadback']={'sourceHash':x['sourceHash'],'outputHash':x['outputHash'],'meshCount':len(x['source']['meshes']),'meshCountOut':len(x['output']['meshes']),'clipCount':len(x['source']['animations']),'clipCountOut':len(x['output']['animations']),'exactLoadedMeshes':x['source']['meshes']==x['output']['meshes'],'exactLoadedAnimations':x['source']['animations']==x['output']['animations'],'three':x['three'],'loadMs':x['loadMs']}
 # Actual strict crossings, no semantic root exemptions on these three pair tests.
 import sys
 gatep=a.qa/'strict_crossing_gate.py';assert sha(gatep)==cfg['strictGateSha256'];sys.path.insert(0,str(a.qa));import strict_crossing_gate as cross
 def mesh(p,name):
  j,b,ar,im=glb(p);n=next(nn for nn in j['nodes'] if nn.get('name')==name);pr=j['meshes'][n['mesh']]['primitives'][0];return ar(pr['attributes']['POSITION']).astype(float),ar(pr['indices']).reshape(-1,3).astype(int)
 testing=[('joined-eye',a.head,'R actual inner-lid ring','R actual sclera region'),('opposite-iris',a.head,'R actual iris region','L actual iris region'),('bad-cheek',a.bad,'Front cheek lock -1 solid','Actual neutral cranium')]
 native_reports={}
 for label,p,x,y in testing:
  v,f=mesh(p,x);w,g=mesh(p,y);report=json.loads((out/f'measure-{label}.stdout').read_text());native_reports[label]={'actualStrictPairs':len(cross.cross_exact(v,f,w,g)),'measure':report}
 v,f=mesh(a.bad,'Long side curl -1 solid');_,idx,inv=np.unique(np.rint(v/1e-7).astype(np.int64),axis=0,return_index=True,return_inverse=True);native_reports['badLongSelfPairs']=len(cross.exact(v[idx],inv[f],np.ones(len(f),bool)))
 reports={}
 for p in sorted(out.glob('validate-*.stdout')):
  try:x=json.loads(p.read_text());di=x.get('diagnostics',[]);reports[p.stem]={'valid':x.get('valid'),'summary':x.get('summary'),'counts':dict(collections.Counter(q.get('code')for q in di)),'TL306and308':[q for q in di if q.get('code')in ['TL306','TL308']], 'errorExamples':[q for q in di if q.get('severity')=='error'][:10]}
  except Exception:reports[p.stem]={'unreadable':True}
 timing=json.loads((out/'native-run-receipt.json').read_text())
 timing_modes={k:sum(timing[f'{i:02d}-{k}']['seconds']for i in range(8))for k in ['color','clay','mask']}
 cam_reports=[json.loads((out/f'camera-validate-{i:02d}.stdout').read_text()) for i in range(8)]
 expected_bounds=np.concatenate([mesh(a.head,n['name'])[0] for n in glb(a.head)[0]['nodes']if 'mesh'in n])
 bound=reports['validate-head-strict']['summary']['worldBounds'];actual_bounds={'min':expected_bounds.min(0).tolist(),'max':expected_bounds.max(0).tolist(),'maxAbsM':float(np.max(np.abs(np.r_[bound['min'],bound['max']]-np.r_[expected_bounds.min(0),expected_bounds.max(0)])))}
 r={'protocolSha256':sha(P/'protocol.md'),'configSha256':sha(P/'config.json'),'sourceStaticBounds':actual_bounds,'cameraReadback':[{'camera':x['summary']['camera'],'resolvedAssets':x.get('resolvedAssets'),'assetDiagnostics':x.get('assetDiagnostics')}for x in cam_reports],'rows':rows,'gates':G,'repeatNative':repeat_native,'stockRepeatPixelsExact':bool(np.array_equal(stock,repeat)),'stockRepeatPngExact':sha(out/'stock.png')==sha(out/'stock-repeat.png'),'exports':ex,'validation':reports,'measure':native_reports,'nativeReferenceMetric':json.loads((out/'reference-front.stdout').read_text()),'runtime':{'nativeColorClayMaskSeconds':timing_modes,'nativeTotal24Seconds':sum(timing_modes.values()),'nativeRuns':{k:{'seconds':v['seconds'],'returncode':v['returncode']}for k,v in timing.items()},'stock':json.loads((out/'stock-run-receipt.json').read_text())}, 'scope':'Real static source head projection and ordinary GLB fidelity; approximate source cameras; strict and native linter distinct.'}
 (out/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(G)
if __name__=='__main__':main()
