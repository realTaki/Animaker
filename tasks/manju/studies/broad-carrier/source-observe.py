from pathlib import Path
import json,hashlib,os
import numpy as np
from PIL import Image
D=Path(__file__).parent;S=Path(os.environ.get('MANJU_SOURCE_STUDY','/workspace/animaker-manju-model62/dist/manju-study'))
E=S/'native-face-template/complete-head';C=json.loads((D/'cameras.json').read_text());FIT=[0,45,86,115,138,176]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def paths(f):
 a=(E/f'source-f{f:03}.png',E/f'whole-f{f:03}.png')if f in [45,115]else (S/'source'/f'crop-f{f:03}.png',S/'source'/f'whole-f{f:03}.png')
 o=C['frames'][str(f)];assert sha(a[0])==o['rgbCropSha256'] and sha(a[1])==o['wholeMaskSha256']
 return a
def support(f,Y):
 _,p=paths(f);m=np.asarray(Image.open(p).convert('L'))>127;o=C['frames'][str(f)];y=np.rint(180+(o['centerY']-Y)*264).astype(int);rows=[]
 for i in y:
  u=np.flatnonzero(m[i]);rows.append(([(u[0]-o['centerX'])/264,(u[-1]-o['centerX'])/264] if len(u) else [np.nan,np.nan]))
 return np.array(rows)
if __name__=='__main__':
 Y=np.arange(.08,.961,.025);pairs=[]
 for f,g in [(0,138),(86,176),(45,115)]:
  a=support(f,Y);b=-support(g,Y)[:,::-1];diff=np.abs(a-b)*264
  da=abs(abs(C['frames'][str(f)]['yaw']-C['frames'][str(g)]['yaw'])-180)
  pairs.append(dict(framePair=[f,g],oppositionMismatchDegrees=da,illustrativeUpperRadius045HProjectionBoundPx=.45*264*2*np.sin(np.deg2rad(da)/2),allRowsAbsDifferencePx={'median':float(np.median(diff)),'p95':float(np.percentile(diff,95)),'max':float(diff.max())},sourceRowsY=Y.tolist(),sourceA= a.tolist(),sourceBOpposite=b.tolist()))
 # Actual direct support at manually meaningful source height stations, no candidate/reference registration changed.
 ys=np.array([.95,.9,.82,.75,.68,.6,.52,.44,.36,.28,.20,.16,.12,.08,.04])
 out={'sourceCameraSHA256':sha(D/'cameras.json'),'sourceFitFrames':FIT,'sourceOppositionDiagnostic':pairs,'supportHeightStationsH':ys.tolist(),'sourceSupportH':{str(f):support(f,ys).tolist()for f in FIT},'scope':'Actual two-dimensional observed silhouette support; paired opposite mismatch combines source pose, camera uncertainty, ears and possible render drift. No true 3D, no model-based camera adjustment. Fit-visible reference only.'}
 (D/'source-observations.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print([(x['framePair'],x['allRowsAbsDifferencePx'],x['illustrativeUpperRadius045HProjectionBoundPx'])for x in pairs])
