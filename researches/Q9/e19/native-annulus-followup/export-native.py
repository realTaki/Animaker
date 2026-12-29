"""Use the verified standard native GLB encoder, exact CC0 Akane rig, two diagnostic shoulder rotations.
Export candidate local patches before held. Export original truth/finite context only after candidate binary freeze.
Original full FBX and raw body geometry never edited."""
from pathlib import Path
import sys,json,hashlib,importlib.util,numpy as np
D=Path(__file__).parent;S=Path('${ANIMAKE_NATIVE_BEND_STUDY_ROOT}/export.py');spec=importlib.util.spec_from_file_location('native',S);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.D=D
m.poses=lambda:{'ShoulderRaise_X':{'UpperArm_L':('x',35)},'ShoulderAdduct_X':{'UpperArm_L':('x',-55)}}
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();rig=dict(np.load(D/'observation/rim-rig.npz'))
assert len(rig['joints'])==107 and 'UpperArm_L' in rig['joints']
if '--truth-context' in sys.argv:
 assert (D/'candidate-freeze.sha256').exists()
 # Actual native target patch directed indices. Exterior raw context unchanged;
 # create finite-weight-only diagnostic copy explicitly excluding invalid remote faces.
 a=np.load(D/'eval-private/true-native-patch.npz');c=np.load(D/'eval-private/true-native-context.npz');cu=np.r_[a['cuff0'],a['cuff1']]
 rt=m.export('truth-native',a['P'],a['F'],a['W'],cu,np.arange(len(cu)),rig)
 good=c['validWeightRows'][c['F']].all(1);assert int((~good).sum())==231;F=c['F'][good];u,iv=np.unique(F,return_inverse=True)
 rc=m.export('context-finite-native',c['P'][u]-rig['origin'],iv.reshape(-1,3),c['W'][u],np.empty(0,int),np.empty(0,int),rig)
 np.savez_compressed(D/'eval-private/context-native-map.npz',originalRawVertexIDs=u,originalContextFaceIDs=c['nativeFaceIDs'][good],originalContextFaceRows=np.flatnonzero(good),poseExcludedFaceIDs=c['nativeFaceIDs'][~good])
 out={'truth':rt,'contextFinite':rc,'nativePOSEExcludedDistantOriginalFaceCount':int((~good).sum()),'contextMapSHA':sha(D/'eval-private/context-native-map.npz'),'sourceScope':'Actual finite diagnostic source context; original raw source NaN hand rows excluded only from pose check. Original full source rest context retained separately.'}
 (D/'eval-private/truth-context-export.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
else:
 out={}
 for k in ('A-radial','B-nonaxis'):
  a=np.load(D/(k+'-geometry.npz'));cu=a['boundary'];order=np.r_[a['rim0ObservedOrder'],25+a['rim1ObservedOrder']];r=m.export(k,a['P'],a['F'],a['W'],cu,order,rig);out[k]=r;print(k,r['GLB_sha256'],r['max_bind_TRS_residual'])
 (D/'candidate-native-export.json').write_text(json.dumps(out|{'nativeEncoderExactSHA':sha(S)},indent=2)+'\n')
