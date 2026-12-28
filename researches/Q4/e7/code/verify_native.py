"""Compare real stock Blender evaluated vertices against independent frozen glTF native evaluation."""
from native import *
import collections
def main():
 O=D/'evaluation';R0=O/'native';fr=json.loads((D/'candidate'/'freeze.json').read_text());assert all(sha(D/k)==v for k,v in fr['files'].items())
 j,b,h=glb(D/'candidate'/'retarget.glb');S=Scene(j,b);n=json.loads((R0/'native-receipt.json').read_text());assert n['candidateSHA256']==h and n['stockVersion']=='5.2.6';Z=np.load(R0/'native-readback-private.npz');names=S.nm
 assert len(n['rows'])==18
 rec=[]
 for row in n['rows']:
  t,clip=anim(j,b,row['clip']);mat=S.world(clip,tt=t,t=row['time']);out={}
  for name,v in row['meshes'].items():
   i=names[name];x=S.deform(mat,i);F=S.mesh(i)['I'];key=f"{row['arm']}_{row['index']}_{name.replace(' ','_')}";z=Z[key+'_P'];actual=np.c_[z[:,0],z[:,2],-z[:,1]];other=Z[key+'_I'];same=bool(np.array_equal(F,other));assert len(x)==len(actual)
   err=norm(x-actual);out[name]=dict(actualVertices=len(actual),actualTriangles=len(other),indicesExact=same,maxMetres=float(err.max()),rmsMetres=float(np.sqrt(np.mean(err**2))))
  assert all(sha(R0/x['file'])==x['sha256']for x in row['renders'])
  rec.append(dict(arm=row['arm'],index=row['index'],time=row['time'],meshes=out,renders=row['renders']))
 peak=max(v['maxMetres']for row in rec for v in row['meshes'].values());allI=all(v['indicesExact']for row in rec for v in row['meshes'].values())
 write(O/'native-verification.json',dict(candidateSHA256=h,freezeSHA256=sha(D/'candidate'/'freeze.json'),actualStockReceiptSHA256=sha(R0/'native-receipt.json'),actualPrivateArraysSHA256=sha(R0/'native-readback-private.npz'),stockVersion=n['stockVersion'],nativeRows=rec,maxMetres=peak,exactIndices=allI,numericG6=bool(peak<=.0001 and allI)))
 print('STOCK verification',peak,allI,'G6',peak<=.0001 and allI)
if __name__=='__main__':main()
