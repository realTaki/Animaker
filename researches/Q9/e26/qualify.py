"""Source-only qualification and neutral calibration, no global endpoint delta read."""
from body_model import *
from PIL import Image
import time
S=Path('${ANIMAKE_SIROINO_SOURCE_AUDIT_ROOT}/PC-source-private.npz')
assert sha(S)=='0f3c04fd75dedd1685e6710afc5fcc9523c42528750325708332d44f1af488f3'
a=np.load(S);P=a['P'];F=a['F'];names=list(a['morph_names']);assert P.shape==(8421,3)and F.shape==(16704,3)
# np.load loads the morph array; only named local keys used for prior. Target All_* not accessed/indexed.
allD=a['morphP']
keys={n for g in GROUPS for r in g for n in r};assert not any(n.startswith('All_')for n in keys)
local={n:allD[names.index(n)].copy()for n in sorted(keys)}
Dmat=np.array([[sum((local[k]for k in g[j]),np.zeros_like(P))for g in GROUPS]for j in range(len(CLASSES))])
np.savez_compressed(D/'prior-private/local-only.npz',P=P,F=F,groupD=Dmat)
# Raw source native feature provenance; no hidden target geometry.
localrec={n:{'movedNativeVertices':int((np.linalg.norm(z,axis=1)>1e-7).sum()),'maxDeltaMM':float(np.linalg.norm(z,axis=1).max()*1000),'dpSHA':hashlib.sha256(z.tobytes()).hexdigest()}for n,z in local.items()}
out={'sourcePriorExactSHA':sha(S),'sourceRawFBXSHA':'73aa62ee0a8805cda3a1649ffffb4a4899412f4da60bd206787602c7c19af0b0','localOnlySHA':sha(D/'prior-private/local-only.npz'),'nativeT':len(F),'nativeV':len(P),'nativeSourceMorphCount':len(names),'localSourceKeyCount':len(keys),'regionalOrder':NAMES,'branches':CLASSES,'regionalNamedFunctions':GROUPS,'localSourceKeyReceipt':localrec,'actualSourceZeroKeys':[(CLASSES[j],NAMES[i]) for j in range(3)for i in range(8)if not Dmat[j,i].any()],'nativeCamera':[camera(y).describe()for y in TRAIN],'scope':'Known original licensed headless body geometry and local source function prior only, source-target All_* deltas not included in local-only prior. No candidate.'}
for y in TRAIN:
 t=time.perf_counter();rgb=render(P,F,y);f=D/f'results/neutral-{y}.png';Image.fromarray(rgb).save(f);mask=rgb_mask(rgb);assert not (mask[0].any()or mask[-1].any()or mask[:,0].any()or mask[:,-1].any());out[f'neutralView{y}']={'rgbSHA':sha(f),'observedForegroundPixels':int(mask.sum()),'renderSec':time.perf_counter()-t}
(D/'results/source-qualification.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items()if k!='localSourceKeyReceipt'},indent=2))
