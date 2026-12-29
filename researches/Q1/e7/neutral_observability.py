"""Scout only: original neutral native head observations; no target morphology acquisition or fitting."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'${ANIMAKE_HISTORICAL_E20_STUDY}')
from model import Model
D=Path(__file__).resolve().parent
m=Model();out={'nativeRawFBXSHA':m.rawSHA,'originalAtlasSHA':m.textureSHA,'selectedActualNativeTriangles':len(m.F),'sourceCamera':m.camera(0).describe(),'cases':[]}
def iris(rgb):
    q=rgb.astype(int);yy,xx=np.ogrid[:q.shape[0],:q.shape[1]]
    return (q[:,:,0]>=120)&(q[:,:,0]-q[:,:,1]>=80)&(q[:,:,0]-q[:,:,2]>=80)&(yy>=195)&(yy<260)
def outer(rgb):return np.any(rgb!=240,axis=2)
ims=[]
for y in [-70,-35,0,35,70]:
    r=m.render(m.P,y);im=r['rgb'];a=iris(im);z=outer(im);yy,xx=np.nonzero(a)
    n,l,st,ct=cv2.connectedComponentsWithStats(a.astype('u1'),8)
    q=[{'n':int(st[k,cv2.CC_STAT_AREA]),'centroid':ct[k].tolist()}for k in range(1,n)if st[k,cv2.CC_STAT_AREA]>=10]
    p=D/f'actual-neutral-{y:+d}.png';Image.fromarray(im).save(p)
    out['cases'].append({'yaw':y,'actualObservedRGBSHA':hashlib.sha256(p.read_bytes()).hexdigest(),'actualOrdinaryRGBNonbackgroundPixels':int(z.sum()),'actualOrdinaryRedPixels':int(a.sum()),'largeObservedPigmentComponents':q})
    bb=im.copy();bb[a]=[32,155,255];ims.append((y,im,bb))
board=Image.new('RGB',(5*250,530),(240,244,248));dr=ImageDraw.Draw(board);ft=ImageFont.load_default(size=16)
dr.text((8,6),'Actual original Akane neutral RGB only: observed stable red iris pigment (blue overlay)',font=ft,fill=(20,32,42))
for i,(y,im,b)in enumerate(ims):
    dr.text((10+i*250,29),f'{y:+d}°',font=ft,fill=(20,32,42))
    board.paste(Image.fromarray(im).resize((246,246)),(i*250+2,51))
    board.paste(Image.fromarray(b).resize((246,246)),(i*250+2,300-18))
board.save(D/'neutral-pigment-observability.jpg',quality=90)
# Source actual native original independent ear-only morph support; no target geometry computed/rendered.
out['sourceArtistEarFunctions']=[]
for k in ['ears_Large','ears_long']:
    d=m.G['shapes'][k];z=np.linalg.norm(d,axis=1)
    r={'name':k,'originalNativeSupport':[{'component':i,'changedV':int((z[x['rawVIndices']]>1e-7).sum()),'maxMM':float(z[x['rawVIndices']].max()*1000)}for i,x in enumerate(m.cc)if (z[x['rawVIndices']]>1e-7).any()]}
    out['sourceArtistEarFunctions'].append(r)
out['scope']='Actual neutral source observation and original native key support only. No target render or fitting/truth camera recovery, no candidate.'
(D/'qualification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
