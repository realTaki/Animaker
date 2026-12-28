"""Render comparison boards from already frozen numeric receipt, NO pose fit."""
from observe import *
r=json.load(open(D/'actual-and-generated-camera-receipt.json'));base=source();ANGLES=np.array(r['libraryAngles']);sheet=Image.open(G/'face-shell-eight-view-ai.png').convert('RGB');sw,sh=sheet.size
def tile(i):
 c=i%4;k=i//4
 return sheet.crop((round(c*sw/4),round(k*sh/2),round((c+1)*sw/4),round((k+1)*sh/2)))
BW=194;BH=225
board=Image.new('RGB',(5*BW,3*BH+51),'#223342');dr=ImageDraw.Draw(board);dr.text((5,3),'PRIVATE ACTUAL SOURCE MODEL / GENERATED SAME-ANCHOR / NEAREST ACTUAL KNOWN-CAMERA VIEW',fill='white')
dr.text((5,19),'Generated nominal angle is not calibrated truth. All automatic corrections abstained; back shell is unobserved.',fill='#e6c4a4')
for j,i in enumerate([0,1,2,6,7]):
 o=r['generatedResults'][str(i)];nom=o['nominalYaw'];est=o['joint']or o['mask'];y=ANGLES[np.argmin(abs(ANGLES-est['yaw']))];sourceSame=actual_image(base[str(nom)]);sourceNearest=actual_image(base[str(int(y))]);ai=tile(i);paint=draw(ai,o['observations'],mask_image(ai))
 for k,im in enumerate([sourceSame,paint,sourceNearest]):
  crop=im.crop((100,105,535,520)) if k!=1 else im
  board.paste(crop.resize((BW,BH),Image.Resampling.LANCZOS),(j*BW,51+k*BH))
 dr.text((j*BW+3,33),f'nom {nom:+d} / joint {est["yaw"]:+.1f}',fill='white');dr.text((j*BW+3,44),f'known nearest {y:+.0f}',fill='#e8c2a1')
board.save(D/'actual-ai-camera-pairs-private.jpg',quality=94)
# Independent known-camera actual inputs, estimated (nearest actual library source) and known angle scores.
fs=sorted(r['actualResults']['held'],key=float);board=Image.new('RGB',(len(fs)*BW,2*BH+49),'#233340');dr=ImageDraw.Draw(board);dr.text((7,5),'ACTUAL KNOWN CAMERA HOLDOUT / OBSERVED RGB MARKERS / NEAREST ACTUAL TEMPLATE',fill='white')
for j,k in enumerate(fs):
 p=r['actualResults']['held'][k];est=p['joint']or p['mask'];a=ANGLES[np.argmin(abs(ANGLES-est['yaw']))];which='joint'if p['joint']else 'mask only';im=actual_image(base[k]);lib=actual_image(base[str(int(a))]);paint=draw(im,p['observations'],mask_image(im))
 for i,s in enumerate([paint,lib]):board.paste(s.crop((100,105,535,520)).resize((BW,BH),Image.Resampling.LANCZOS),(j*BW,49+i*BH))
 dr.text((j*BW+4,20),f'true {float(k):+.1f} / {which}',fill='white');dr.text((j*BW+4,32),f'est {est["yaw"]:+.1f} / template {a:+.0f}',fill='#ade2d9'if p['jointGate']else '#f1b087')
board.save(D/'actual-held-camera-pair.jpg',quality=93)
