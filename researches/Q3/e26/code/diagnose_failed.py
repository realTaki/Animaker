"""Exact deterministic physical readback of frozen row fits, no fit/export/source truth/held."""
from pathlib import Path
import json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import PchipInterpolator
from fit import polygon,physical,topology,Camera,raster
from strict_crossing_gate import exact
from render_views import clay,visible_edges
D=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def arrayhash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def camera(q):return Camera(q['target_m'],q['picture_height_m'],q['yaw_deg'],q['pitch_deg'],tuple(reversed(q['pixels'])))
def main():
 st=time.monotonic();fit=json.loads((D/'fit-receipt.json').read_text());fr=json.loads((D/'candidate-freeze.json').read_text());obs=json.loads((D/'observations/observed-rows.json').read_text());assert fr['beforeHeldTrueGeometry']and not fr['bothValid']and sha(D/'fit-receipt.json')==fr['fitReceiptSHA']
 assert fit['bothRowsValid'] and fit['arms']['A']['actualGeometryGate'] and not fit['arms']['B']['actualGeometryGate']
 rows=obs['observedRows'];theta=np.unwrap([r['observedInitialThetaRad']for r in rows[1:-1]]);signs=[r['vSignTowardCamera']for r in rows[1:-1]];assert len(set(signs))==1;sign=signs[0]
 t=np.array([r['normalizedT']for r in rows]);y=np.array([r['yMm']for r in rows]);tt=np.linspace(0,1,16);yy=np.linspace(y[0],y[-1],16);ends=[]
 for r,ang in ((rows[0],theta[0]),(rows[-1],theta[-1])):
  su=r['orthoSupportXZMm'];rr=max(.25,min(su[1]-su[0],su[3]-su[2])/2);ends.append([*r['observedXZBboxCenterMm'],ang,rr,rr,0.])
 geom={};rowsQ={};rec={}
 for a in ('A','B'):
  f=fit['arms'][a];q=np.vstack([ends[0],[r['coefficientsMmRadians']for r in f['rows']],ends[1]]);q16=PchipInterpolator(t,q,axis=0)(tt);P,I=physical(q16,yy,sign);g=topology(P,I);assert g==f['geometry']
  pairs=exact(P.astype(float),I,np.ones(len(I),bool));geom[a]=(P,I,pairs);rowsQ[a]=q
  tri=I[pairs] if len(pairs)else np.empty((0,2,3),int)
  bands=[[sorted(set(int(v)//8 if v<128 else (0 if v==128 else 15)for v in face))for face in pair]for pair in tri]
  rec[a]={'originalTopologyReceiptExactlyReproduced':True,'reconstructedCanonicalP_SHA':arrayhash(P),'reconstructedIndex_SHA':arrayhash(I),'strictPairs':pairs.tolist(),'pairVertexRingBands':bands,'actualGeneratedRingParamsMmRadians':q16.tolist(),'trainHValuesMm':q[:,5].tolist()}
  print(a,g,'pairs',pairs.tolist(),'bands',bands,flush=True)
 # Training source actual row supports displayed as sparse lines in same observed cameras.
 F='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';font=ImageFont.truetype(F,20);small=ImageFont.truetype(F,13)
 S=340;im=Image.new('RGB',(3*S,3*(S+27)+70),'#eeeae2');dr=ImageDraw.Draw(im);dr.text((9,4),'Actual failed physical geometry | observed rows / ellipse / curved rail',font=font,fill='#243951');dr.text((9,34),'Sparse true source observations only. B red marks visible incident facets of strict self pairs; no held source acquired.',font=small,fill='#243951')
 C=[camera(q)for q in obs['sourceCameras']];M=C[0].span*1000/512
 for j,c in enumerate(C):
  ref=Image.new('RGB',(512,512),'#fafafa');draw=ImageDraw.Draw(ref)
  for r in rows:
   y0=r['row'];su=r['orthoSupportXZMm']
   if j==0:x=np.array(su[:2])
   elif j==1:x=np.array([-su[3],-su[2]])
   else:
    if 'thirdSupportUMm'not in r:continue
    x=np.array(r['thirdSupportUMm'])
   x=(x-np.dot(c.axes[0],c.target)*1000)/M+256;draw.line((float(x[0]),y0,float(x[1]),y0),fill='#444e5a',width=2)
   if j==2:
    for xp in r['thirdSampleColumns']:draw.ellipse((xp-1,y0-1,xp+1,y0+1),fill='#367db5')
  tiles=[ref]
  for a in ('A','B'):
   P,I,p=geom[a];hit,_,near=raster(c(P),I,c.size,one_sided=False);im0=clay(P,I,hit,c);wire=visible_edges(c(P),I,near,c.span*.0006);im0[wire]=[55,70,86]
   if len(p):sel=(hit>=0)&np.isin(hit,np.unique(p));im0[sel]=[220,55,42]
   tiles.append(Image.fromarray(im0))
  for k,(tile,lab)in enumerate(zip(tiles,('actual source row supports','A: strict self0','B: strict self11'))):
   x=k*S;y0=70+j*(S+27);im.paste(tile.resize((S,S)),(x,y0));dr.text((x+4,y0+S+4),f'{lab} | yaw {c.yaw:+g}',font=small,fill='#203951')
 im.save(D/'actual-failed-training-geometry.jpg',quality=94)
 # Actual visible depth traces at selected TRAIN rows, plot exact fitted section polygons in common camera u/N plane.
 right=C[2].axes[0][[0,2]];back=C[2].axes[2][[0,2]];K=[5,6,7,8];W,H=450,300;im2=Image.new('RGB',(2*W,2*(H+38)+64),'#eeeae2');draw=ImageDraw.Draw(im2);draw.text((8,4),'Actual TRAIN rows | same observed visible depth, different fitted sections',font=font,fill='#243951');draw.text((8,33),'Blue ellipse / purple curved rail / dark real visible-depth samples; no hidden native section shown.',font=small,fill='#243951')
 for ii,k in enumerate(K):
  r=rows[k];actual=np.asarray(r['thirdVisibleSamplesU_NMm']);pa=[]
  for a in ('A','B'):
   p=polygon(rowsQ[a][k],sign);pa.append(np.c_[p@right,p@back])
  allp=np.vstack([actual,*pa]);mn=allp.min(0);mx=allp.max(0);center=(mn+mx)/2;span=max(mx-mn)*1.12;left=ii%2*W;top=64+ii//2*(H+38)
  pix=lambda q:np.c_[left+W/2+(q[:,0]-center[0])*H/span,top+H/2-(q[:,1]-center[1])*H/span]
  draw.rectangle((left+3,top+3,left+W-3,top+H-3),fill='#f9f9f9')
  for p,c in zip(pa,('#326bb3','#a83a92')):
   v=pix(np.vstack([p,p[0]]));draw.line([tuple(x)for x in v],fill=c,width=3)
  act=pix(actual);draw.line([tuple(x)for x in act],fill='#344352',width=1)
  for x,y in act:draw.ellipse((x-2,y-2,x+2,y+2),fill='#172332')
  draw.text((left+5,top+H+3),f"row {r['row']} | B h={rowsQ['B'][k,5]:.2f}mm | same actual visible samples",font=small,fill='#243951')
 im2.save(D/'actual-train-section-camber.jpg',quality=95)
 out={'scope':'Deterministic physical replay from frozen row coefficients only; same original topology receipts; no original candidate P hash was serialized before geometry gate failure. No new fit, no GLB/export, no held source/mesh/depth access. Reconstructed array hashes identify diagnostic exact repeat of construction. Red marks strict-pair incident triangle faces, not exact intersection witness points.',
      'freezeSHA':sha(D/'candidate-freeze.json'),'originalFitReceiptSHA':sha(D/'fit-receipt.json'),'bothRowsSolveValid':True,'bothPhysicalValid':False,'arms':rec,'boards':{p.name:sha(p)for p in D.glob('actual-*.jpg')},'elapsedDiagnosticSeconds':time.monotonic()-st}
 save(D/'failed-geometry-diagnostic-receipt.json',out)
 print('actual diagnostic complete',out['boards'],flush=True)
if __name__=='__main__':main()
