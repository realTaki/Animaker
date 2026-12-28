"""Only compare the postfreeze B carrier-color technical repair; no refit, no full physical rescore."""
from common import *
from evaluate import cmp
def main():
 out=D/'evaluation';res=json.loads((out/'result.json').read_text());r=json.loads((D/'consumer-attribute-fix.json').read_text())
 assert sha(out/'result.json')==r['originalResultSHA256'] and sha(D/'candidate'/'C-yaw-native.glb')==r['originalCandidateSHA256'] and sha(D/'candidate'/'paint-frames-private.json')==r['originalPaintSHA256']
 rows={};fix=None
 for s in ['stock','blink']:
  a=np.asarray(Image.open(out/f'actual-{s}.png').convert('RGB'));b=np.asarray(Image.open(out/f'actual-{s}-attribute-fix.png').convert('RGB'));assert a.shape==b.shape
  # Only B RGB row (row2) allowed changes. A and C original color/ID and B actual semantic IDs exactly preserved.
  data=[int(np.any(a[i*H:(i+1)*H]!=b[i*H:(i+1)*H],axis=2).sum())for i in range(6)]
  assert all(v==0 for i,v in enumerate(data)if i!=2),(s,data)
  r0=json.loads((out/f'{s}-receipt.json').read_text());r1=json.loads((out/f'{s}-attribute-fix-receipt.json').read_text());assert r0==r1
  rows[s]=dict(originalImageSHA256=sha(out/f'actual-{s}.png'),correctedImageSHA256=sha(out/f'actual-{s}-attribute-fix.png'),originalReceiptSHA256=sha(out/f'{s}-receipt.json'),correctedReceiptSHA256=sha(out/f'{s}-attribute-fix-receipt.json'),identicalAllReceiptValues=True,pixelDifferencesByRow=data)
  if s=='stock':fix=b
 rr=[]
 for i,f in enumerate([0,25,35,50,65,72,80]):
  src=D/('held'if f in P['trueSourceCamera']['heldFrames']else'train')/f'source-{f:03d}.png';m=source_label(src,f);rgb=fix[2*H:3*H,i*W:(i+1)*W];o=ids(fix[3*H:4*H,i*W:(i+1)*W]);actual=label(rgb,(o>0)&(o<4));rr.append(dict(frame=f,held=f in P['trueSourceCamera']['heldFrames'],correctedBColorProxy=cmp(m,actual)))
 ag={}
 for k in ('union','iris','dark','white'):
  v=[x['correctedBColorProxy'][k]for x in rr if x['held'] and x['correctedBColorProxy'][k] is not None];ag[k]={'meanContourPx':float(np.mean([z['meanContourPx']for z in v])),'meanIoU':float(np.mean([z['IoU']for z in v])),'frames':len(v)}
 dump(out/'consumer-attribute-fix-result.json',dict(scope='B white carrier vertex-color attribute compatibility only; original source/paint/candidate unchanged; all original actual semantic/transition/blink/default/physical verdicts unchanged. A/C and B IDs and all stock receipt values exact. Recompute ONLY B RGB secondary diagnostic. Original first result retained.',originalResultSHA256=r['originalResultSHA256'],originalAndCorrected=rows,correctedBColorProxyRows=rr,correctedBHeldColorProxyAggregate=ag))
 print('Exact image/semantic proof',rows,'corrected B proxy',ag)
if __name__=='__main__':main()
