"""Read-back independent native binary/pose and semantic equivalence check.
No output edit; compares all ordinary source roles. Direct raw signatures use exact accessor contents.
"""
from pathlib import Path
from copy import deepcopy
import numpy as np,json,hashlib,sys,time
from glb import GLB,S,SOURCE
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
def signature(g):
 d=deepcopy(g.doc)
 # compare complete standard referenced payload, preserving all metadata and order
 for n in d['nodes']:n.pop('skin',None)
 for m in d['meshes']:
  for p in m['primitives']:
   a=p['attributes'];a.pop('JOINTS_0',None)
   for k in a:a[k]=g.rawsig(a[k])
   if 'indices'in p:p['indices']=g.rawsig(p['indices'])
   for t in p.get('targets',[]):
    for k in t:t[k]=g.rawsig(t[k])
 for a in d.get('animations',[]):
  for s in a['samplers']:
   for k in ['input','output']:s[k]=g.rawsig(s[k])
 for im in d.get('images',[]):
  j=im['bufferView'];im['bufferView']=hashlib.sha256(g.view(j)).hexdigest()
 # Buffer layout and skin domains are the only intentional differences.
 for k in ['skins','accessors','bufferViews','buffers']:d.pop(k)
 return d
def pose_check(a,b,c):
 pa=a.parts(clip=c.get('clip'),time=c.get('time',0),morphs=c.get('morphs',{}));pb=b.parts(clip=c.get('clip'),time=c.get('time',0),morphs=c.get('morphs',{}))
 assert [p.name for p in pa]==[p.name for p in pb];mx=0.;sx=0.;n=0;exact=0;neq=0
 h1=hashlib.sha256();h2=hashlib.sha256()
 for x,y in zip(pa,pb):
  assert np.array_equal(x.triangles,y.triangles) and x.two_sided==y.two_sided and x.points.shape==y.points.shape
  d=np.linalg.norm(x.points-y.points,axis=1);mx=max(mx,float(d.max()));sx+=float((d*d).sum());n+=len(d);neq+=int(np.count_nonzero(d));exact+=int(np.array_equal(x.points,y.points))
  h1.update(x.points.astype('<f4').tobytes());h2.update(y.points.astype('<f4').tobytes())
 return {'actualCase':c,'actualPartCount':len(pa),'actualExactFloat64Parts':exact,'actualV':n,'actualNonexactFloat64Vertices':neq,'actualMaxPosedWorldErrorM':mx,'actualRMSPosedWorldErrorM':(sx/n)**.5,'actualOriginalFloat32WorldSHA256':h1.hexdigest(),'actualCandidateFloat32WorldSHA256':h2.hexdigest()}
def check(a,b):
 d=a.doc;e=b.doc;assert signature(a)==signature(b)
 positive=zero=0;gm=0;ibm=0;zeroSrc=0;zeroDst=0;weightExact=0;rows=[]
 for i,(x,y)in enumerate(zip(d['nodes'],e['nodes'])):
  assert ('skin'in x)==('skin'in y)
  if 'skin'not in x:continue
  p=d['meshes'][x['mesh']]['primitives'][0]['attributes'];q=e['meshes'][y['mesh']]['primitives'][0]['attributes'];js=a.array(p['JOINTS_0']);jt=b.array(q['JOINTS_0']);ws=a.array(p['WEIGHTS_0']);wt=b.array(q['WEIGHTS_0'])
  st=d['skins'][x['skin']];tt=e['skins'][y['skin']]
  assert ws.dtype==wt.dtype and ws.shape==wt.shape and ws.tobytes()==wt.tobytes() and st['skeleton']==tt['skeleton'] and len(tt['joints'])==len(set(tt['joints']))<=128
  assert np.all(js<len(st['joints']))and np.all(jt<len(tt['joints'])) and js.dtype==jt.dtype
  active=ws>0;empty=ws==0;src=np.asarray(st['joints'])[js];dst=np.asarray(tt['joints'])[jt]
  valid=bool(np.array_equal(src[active],dst[active]));assert valid
  B0=a.array(st['inverseBindMatrices']);B1=b.array(tt['inverseBindMatrices']);sourceMap={j:k for k,j in enumerate(st['joints'])}
  bindEqual=all(B1[k].tobytes()==B0[sourceMap[j]].tobytes()for k,j in enumerate(tt['joints']));assert bindEqual
  assert np.all(jt[empty]==0)
  positive+=int(active.sum());zero+=int(empty.sum());gm+=int(active.sum());ibm+=int(active.sum());zeroSrc+=int(np.count_nonzero(js[empty]));zeroDst+=int(np.count_nonzero(jt[empty]));weightExact+=1
  rows.append({'node':i,'actualGlobalJointPositiveSlotMatches':int(active.sum()),'actualPositiveBindRowMatches':int(active.sum()),'actualZeroWeightSlotsValid':int(empty.sum()),'actualOriginalZeroWeightNonzeroLocalIndexCount':int(np.count_nonzero(js[empty])),'actualCandidateZeroWeightNonzeroLocalIndexCount':0,'actualExactWeightsBytes':True,'actualRootExact':True})
 return {'actualAllNonSkinReferencedSemanticsExact':True,'actualAllSkinWeightBytesExactNodes':weightExact,'actualPositiveSlots':positive,'actualPositiveGlobalJointMatches':gm,'actualPositiveInverseBindRowMatches':ibm,'actualZeroWeightSlots':zero,'actualSourceZeroWeightNonzeroLocalIndices':zeroSrc,'actualCandidateZeroWeightNonzeroLocalIndices':zeroDst,'actualCandidateZeroWeightAllValidProven':True,'nativeRows':rows}
if __name__=='__main__':
 r=json.load(open(D/'candidate-receipt.json'));q=json.load(open(D/'config.json'));out={}
 for k,v in SOURCE.items():
  t=time.monotonic();pa=Path(v['path']);pb=D/'candidates'/(k+'.glb');assert S(pa)==v['sha256']==r['roles'][k]['actualSourceSHA256'] and S(pb)==r['roles'][k]['actualCandidateSHA256']
  a,b=GLB(pa),GLB(pb);m=check(a,b);m['actualSourceViewPayloadBytes']=sum(x['byteLength']for x in a.doc['bufferViews']);m['actualCandidateViewPayloadBytes']=sum(x['byteLength']for x in b.doc['bufferViews'])
  g,h=PosedGLB(pa),PosedGLB(pb);m['actualPoseComparisons']=[pose_check(g,h,c)for c in q['cases']if c['role']==k]
  m['actualIndependentRawAndPoseReadbackWallSeconds']=time.monotonic()-t
  out[k]=m;print(k,'positive',m['actualPositiveSlots'],'zero',m['actualZeroWeightSlots'],'all exact native float32 poses',all(x['actualOriginalFloat32WorldSHA256']==x['actualCandidateFloat32WorldSHA256']for x in m['actualPoseComparisons']),'max',max(x['actualMaxPosedWorldErrorM']for x in m['actualPoseComparisons']),flush=True)
 (D/'independent-native-readback.json').write_text(json.dumps({'scope':'Actual source and B non-skin semantic accessor bytes, positive native global joint & binder rows, zero-weight slots, and independent direct native source pose arrays.','actualCandidateReceiptSHA256':S(D/'candidate-receipt.json'),'roles':out},indent=2)+'\n')
