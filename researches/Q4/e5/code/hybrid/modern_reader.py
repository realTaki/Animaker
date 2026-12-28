"""Post-only compact same-asset supported Blender compatibility verdict (not re-fit)."""
import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
H=Path(__file__).resolve().parent;R=H.parent;O=H/'evaluation'/'modern';a=O/'receipt.json';rec=json.loads(a.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 rows={};good=True;im=Image.new('RGB',(1160,590),(25,30,41));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17);bf=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',21)
 d.text((10,8),'Separate native consumer check | Blender 5.2.6 LTS (same four frozen GLBs)',font=bf,fill='white');d.text((10,37),'Ordinary import without the legacy hash-order workaround; same fixed real native pose.',font=font,fill='white')
 for i,k in enumerate(('source','A','B','C')):
  v=rec['rows'][k];old=(H/'evaluation'/'native-render-exposure' if k=='C' else R/'evaluation'/'native-render-exposure')/f'{k}-receipt.json';q=json.loads(old.read_text())
  fields=['nativeMeshVertices','nativeMeshTriangles','nativeShapeKeys','nativeShapeMovedVertices','nativeShapeMaxMoveM','sourceTargetMaxMoveM','nativeTopologySameAtMorph','nativeMaterialNames','vertexGroups','armatureModifiers','nativeWorldBounds0']
  equal={x:v[x]==q[x] for x in fields};assert all(equal.values())
  d.text((113+i*259,65),k if k=='source' else f'Arm {k}',font=font,fill='white')
  fresh=[]
  for j,view in enumerate(v['views']):
   p=O/view['file'];assert sha(p)==view['sha256'];x=Image.open(p).convert('RGB');assert x.size==(340,340) and np.asarray(x).std()>10
   prev=old.parent/view['file'];y=np.asarray(Image.open(prev).convert('RGB')).astype(float)
   fresh.append(dict(name=view['name'],sha256=sha(p),nonblank=True,perPixelMAERGBUnitsVsOld=float(np.abs(np.asarray(x,dtype=float)-y).mean())))
   im.paste(x.resize((239,239),Image.Resampling.LANCZOS),(113+i*259,90+j*246))
  rows[k]=dict(exactOldNativeFields=equal,actualV=v['nativeMeshVertices'],actualT=v['nativeMeshTriangles'],nativeMaxMoveErrorM=abs(v['nativeShapeMaxMoveM']-v['sourceTargetMaxMoveM']),views=fresh)
  good=good and abs(v['nativeShapeMaxMoveM']-v['sourceTargetMaxMoveM'])<=1e-6 and v['nativeTopologySameAtMorph'] and v['armatureModifiers']==1 and v['vertexGroups']==158
 d.text((10,210),'Neutral',font=font,fill='white');d.multiline_text((10,448),'Mouth\nweight 1',font=font,fill='white')
 board=O/'actual-modern-comparison.jpg';im.save(board,quality=93)
 result=dict(scope='Separate supported native import/projection visual check on exact old mesh files; no geometry reoptimization or replacement of historical 4.3.2 data.',protocolSHA256=rec['protocolSHA256'],receiptSHA256=sha(a),version=rec['version'],buildHash=rec['buildHash'],nativeNumericPass=bool(good),rows=rows,boardSHA256=sha(board))
 (O/'result.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
