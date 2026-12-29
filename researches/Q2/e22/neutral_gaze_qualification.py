"""Source-only actual native neutral observations and native gaze support, no target render/fit."""
import sys,json,hashlib,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
D=Path(__file__).resolve().parent;m=Model()
irisIDs=[13,14,17,18];classes={}
for i in irisIDs:
    v=m.cc[i]['rawVIndices'];classes[i]={'meanX':float(m.P[v,0].mean()),'triangles':len(m.componentTI[i]),'V':len(v)}
print('actual source iris parts',classes)
optical=[i for i,x in classes.items()]
rules=[('A',150,70,90),('B',160,90,100),('C',175,100,115),('D',190,100,115),('E',180,100,125)]
out={'sourceFBXSHA':m.rawSHA,'sourceAtlasSHA':m.textureSHA,'trueSourceNativeIrisParts':classes,'knownGauge':m.camera(0).describe(),'actualSourceNeutralColorObservability':[],'nativeArtistGazeFunctionSupport':[]}
for y in [-75,-58,-35,0,35,58,75]:
    r=m.render(m.P,y,True);im=r['rgb'];owner=r['owner'];q=im.astype(int);yy=np.arange(len(im))[:,None];true=np.isin(owner,optical)
    z={'yaw':y,'actualVisibleIrisWinnerPixels':int(true.sum()),'rules':[]}
    for key,a,b,c in rules:
        mask=(q[:,:,0]>=a)&(q[:,:,0]-q[:,:,1]>=b)&(q[:,:,0]-q[:,:,2]>=c)&(yy>=197)&(yy<265)
        n=mask.sum();good=(mask&true).sum()
        z['rules'].append({'rule':key,'RMin':a,'RGMin':b,'RBMin':c,'ordinaryColorCuePixels':int(n),'sourceOnlyVisibleIrisPrecision':float(good/n)if n else None,'sourceOnlyVisibleIrisColoredCoverage':float(good/true.sum())if true.any() else None})
    fn=D/f'neutral-{y:+d}.png';Image.fromarray(im).save(fn);z['actualNeutralRGBSHA']=hashlib.sha256(fn.read_bytes()).hexdigest()
    out['actualSourceNeutralColorObservability'].append(z)
    print(y,[(k['rule'],k['ordinaryColorCuePixels'],round(k['sourceOnlyVisibleIrisPrecision'],3)if k['sourceOnlyVisibleIrisPrecision']is not None else None)for k in z['rules']])
for k in ['PUPIL_right','PUPIL_left','PUPIL_top','PUPIL_under']:
    d=m.G['shapes'][k];z=np.linalg.norm(d,axis=1);support=[]
    for i,c in enumerate(m.cc):
        v=c['rawVIndices']
        if (z[v]>1e-7).any():support.append({'component':i,'changedV':int((z[v]>1e-7).sum()),'maxMM':float(z[v].max()*1000),'selectedVisibleSourceRoster':i in m.componentTI and bool(np.isin(m.owner,i).any())})
    out['nativeArtistGazeFunctionSupport'].append({'key':k,'nativeSupport':support,'nativeMainSkinPExact':bool(not np.any(d[m.cc[0]['rawVIndices']]))})
out['scope']='Actual original neutral known-source ordinary RGB color threshold calibration, with actual source-only native visible iris labels for scout precision. No author gaze target rendering or fit, no target geometry/part labels.'
(D/'source-neutral-qualification.json').write_text(json.dumps(out,indent=2))
