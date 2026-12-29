"""Known actual Slim/neutral/L sources only, original M sparse metadata not shape Vertex values."""
from model import *
A=raw();g=load(A,target=False);assert not g['truth'];P=g['P'];rows={};masks={}
for k,f in FAMILIES.items():
 rows[k]={};masks[k]={}
 for state,d in [('Slim',g['known'][k+'_Slim']),('N',np.zeros_like(P)),('L',g['known'][k+'_L'])]:
  mm=[mask(g,P+d,k,a)for a in train_angles(k)];r=measure(k,mm);r['originalKnownFieldSHA']=ah(d);r['knownSourceNativeActiveV']=int((np.linalg.norm(d,axis=1)>.00005).sum());r['actualSourceImageMaskSHA']=[ah(z)for z in mm];rows[k][state]=r;masks[k][state]=mm
 ps=[rows[k][s]['scalarMeanMM']for s in ('Slim','N','L')];assert min(np.diff(ps))>1.,(k,ps)
o={'actualOriginalSourceAssetSHA':sha(A),'actualSourceArchiveSHA':hf(S/'private/Akane_1.1_patch.zip'),'actualOriginalNativeAttrs':attrs(g),'fixedPhysicalStationAndCameraDefinitions':FAMILIES,'knownSourceCalibration':rows,'actualSourceKnownMTargetShapeSparseMetadataOnly':{f['target']:g['sourceMetadata'][f['target']]for k,f in FAMILIES.items()},'scope':'Original actual known calibrating author Slim/N/L native source fields and exact actual calibrated source geometric masks from real source body. Separate current target M original sparse metadata only; no M right/shape Vertices, M mask or candidate read. Earlier generic inventory and prior source experiments exposed some M fields as known source inputs in other conditions, no current target target values used; same source lineage, not pristine donor.'}
wr(D/'source-qualification.json',o);print(hf(D/'source-qualification.json'));print({k:[round(v[s]['scalarMeanMM'],6)for s in ('Slim','N','L')]for k,v in rows.items()})
