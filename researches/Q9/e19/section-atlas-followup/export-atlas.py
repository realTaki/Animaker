"""Actual same native diagnostic source rig. C ordinary export before any held; comparator copies only after C freeze."""
from pathlib import Path
import sys,json,hashlib,importlib.util,numpy as np
D=Path(__file__).parent;O=Path('${ANIMAKE_ANNULUS_STUDY_ROOT}');S=Path('${ANIMAKE_NATIVE_BEND_STUDY_ROOT}/export.py');spec=importlib.util.spec_from_file_location('native',S);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.D=D
m.poses=lambda:{'ShoulderRaise_X':{'UpperArm_L':('x',35)},'ShoulderAdduct_X':{'UpperArm_L':('x',-55)},'ShoulderRaise50_X':{'UpperArm_L':('x',50)},'ShoulderAdduct42_X':{'UpperArm_L':('x',-42)}}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();rig=dict(np.load(O/'observation/rim-rig.npz'))
def read_geom(name,p):
 a=np.load(p);cu=a['boundary'];order=np.r_[a['rim0ObservedOrder'],25+a['rim1ObservedOrder']];return m.export(name,a['P'],a['F'],a['W'],cu,order,rig)
if '--comparators'not in sys.argv:
 a=read_geom('C-atlas',D/'C-atlas-geometry.npz');(D/'C-native-export.json').write_text(json.dumps(a,indent=2)+'\n');print(a)
else:
 assert (D/'C-freeze.sha256').exists()
 a=np.load(O/'eval-private/true-native-patch.npz');c=np.load(O/'eval-private/true-native-context.npz');cu=np.r_[a['cuff0'],a['cuff1']]
 truth=m.export('truth-new',a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig)
 good=c['validWeightRows'][c['F']].all(1);u,iv=np.unique(c['F'][good],return_inverse=True);assert int((~good).sum())==231
 context=m.export('context-new',c['P'][u]-rig['origin'],iv.reshape(-1,3),c['W'][u],np.empty(0,int),np.empty(0,int),rig)
 A=read_geom('A-new',O/'A-radial-geometry.npz');B=read_geom('B-new',O/'B-nonaxis-geometry.npz')
 R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
 def native_arrays(g):
  p=g.doc['meshes'][0]['primitives'][0];a=p['attributes'];attrs={k:g.array(v)for k,v in a.items()};attrs['I']=g.array(p['indices']);attrs['INVBind']=g.array(g.doc['skins'][0]['inverseBindMatrices'])
  return attrs
 def clips(g):
  return {q['name']:[[h['target'],g.array(q['samplers'][h['sampler']]['input']).tolist(),g.array(q['samplers'][h['sampler']]['output']).tolist()]for h in q['channels']]for q in g.doc['animations']}
 same={}
 for new,old in [('A-new','A-radial'),('B-new','B-nonaxis'),('truth-new','truth-native'),('context-new','context-finite-native')]:
  x=PosedGLB(D/(new+'.glb'));y=PosedGLB(O/(old+'.glb'));X=native_arrays(x);Y=native_arrays(y);assert X.keys()==Y.keys() and all(np.array_equal(X[k],Y[k])for k in X)
  cl=clips(x);co=clips(y);assert all(cl[k]==v for k,v in co.items())
  same[new]={'originalSHA256':sha(O/(old+'.glb')),'newSHA256':sha(D/(new+'.glb')),'allOriginalNativeGeometryAttributesAndBindExact':list(X),'allOriginalDiagnosticClipChannelsExact':list(co),'onlyNewExplicitDiagnosticClips':[k for k in cl if k not in co]}
 r={'truth':truth,'contextFinite':context,'A':A,'B':B,'C':json.load(open(D/'C-native-export.json')),'originalNativeArraysExactInNewComparators':same,'actualOriginalNativePOSEExcludedFarFaceCount':231,'scope':'Actual existing A/B geometry copies verify identical P/I/N/UV/J/W/skin inverse binds and old motion channel arrays; only two new diagnostic clip definitions. Old geometry and old GLB untouched, no original A/B fit or old-view scoring rerun.'}
 (D/'eval-native-export.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
