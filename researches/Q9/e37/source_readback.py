"""Independent exact native retained source and untouched role semantic payload check."""
from source import *
from copy import deepcopy
from glb import GLB
def sig(g):
 d=deepcopy(g.doc)
 target={d['nodes'][i]['mesh']for i in SIDES.values()}
 for i,m in enumerate(d['meshes']):
  for p in m['primitives']:
   if i in target:
    a=p['attributes'];p['attributes']={k:'retained-native-selected'for k in a};p['indices']='selected-structured-grid';p['extras']['outerCount']='new-proven-outer-grid';continue
   if 'indices'in p:p['indices']=g.rawsig(p['indices'])
   for k in p['attributes']:p['attributes'][k]=g.rawsig(p['attributes'][k])
   for t in p.get('targets',[]):
    for k in t:t[k]=g.rawsig(t[k])
 for a in d.get('animations',[]):
  for s in a['samplers']:
   for k in ['input','output']:s[k]=g.rawsig(s[k])
 for s in d['skins']:s['inverseBindMatrices']=g.rawsig(s['inverseBindMatrices'])
 for x in d.get('images',[]):x['bufferView']=hashlib.sha256(g.view(x['bufferView'])).hexdigest()
 for k in ['accessors','bufferViews','buffers']:d.pop(k)
 return d
def verify(g,p,cand,rows):
 h=GLB(cand);z=PosedGLB(cand);assert sig(g)==sig(h)
 out={}
 for side in SIDES:
  a=native_part(g,p,side);b=native_part(h,z,side);m=rows[side];ids=np.asarray(m['actualRetainedNativeRawIDs']);R=np.array(m['actualOriginalRowsSelected']);C=np.array(m['actualOriginalColsSelected'])
  assert len(b['P'])==1458 and len(b['F'])==2600 and len(ids)==1458 and len(np.unique(ids))==len(ids)
  for k,x in a['raw'].items():assert np.array_equal(x[ids].view('u1'),b['raw'][k].view('u1')),(side,k)
  assert np.array_equal(a['P'][ids],b['P'])
  front=grid_faces(NEWN,NEWM);assert np.array_equal(b['F'][:len(front)],front)and np.array_equal(b['F'][len(front):2*len(front)],front[:,[0,2,1]]+(NEWN+1)*(NEWM+1))
  assert b['primitive']['extras']['outerCount']==len(front)*3
  top=weld_exact(b['P'],b['F']);assert top['boundaryEdges']==top['nonmanifoldEdges']==top['orientationUnbalancedEdges']==0 and top['Euler']==0
  out[side]={'actualExactRetainedOriginalPNJW':True,'actualExactRetainedRestP':True,'actualNativeTriangles':len(b['F']),'actualNativeRawV':len(b['P']),'actualClosure':top}
 return {'actualAllOutsideRoleMeshAttributeAndSourceNodeAnimationSkinMaterialTextureExact':True,'actualCandidateSHA256':S(cand),'actualBoots':out}
