"""Post-frozen ordinary consumer raw geometry comparison and actual projected geometry diagnostics."""
import ctypes,json,sys,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import inspect_source as S
from build_corrective import support,read_unchecked,geom_norm,glb_axes
R=Path(__file__).resolve().parent;O=R/'evaluation';N=O/'native'
def load(f):return json.loads(Path(f).read_text())
def ptr(x):return ctypes.c_void_p(x.ctypes.data)
def clay(lib,P,F,camera,depth,img):
 n=np.array(camera['direction']);u=np.array(camera['up']);rt=S.vec(np.cross(u,n));u=np.cross(n,rt);v=P-np.array(camera['target']);scale=camera['orthographicHeight'];H=img.shape[0]
 YY=np.ascontiguousarray(np.c_[H*(.5+v@rt/scale),H*(.5-v@u/scale),v@n],dtype=np.float64)
 GN=geom_norm(P,F);NN=np.ascontiguousarray(np.c_[GN@rt,GN@u,GN@n],dtype=np.float64)
 color=np.ones((len(P),3),np.float64);uv=np.zeros((len(P),2),np.float64);face=np.ascontiguousarray(F,np.int32);tex=np.zeros((1,1,3),np.uint8);f=np.ones(3,np.float64);light=np.ascontiguousarray(S.vec(np.array([-.3,.65,.8])),np.float64)
 lib.draw(H,H,ptr(YY),ptr(NN),ptr(color),ptr(uv),ptr(face),len(F),ptr(tex),0,0,10497,10497,ptr(f),1,0,1,ptr(light),ptr(depth),ptr(img))
def main():
 src=Path(sys.argv[1]);raster=Path(sys.argv[2]);assert S.sha(raster)=='e3039274d65e49e8a9eb4384a0f8e147af8449670d698dec07fe1161878ba010'
 j,b=S.read(src);q,d=read_unchecked(R/'candidate'/'B-corrected.glb');fr=load(R/'candidate'/'freeze.json');assert all(S.sha(R/k)==v for k,v in fr['files'].items())
 data=load(O/'physical-result.json');rest=S.world(j)
 A=np.load(N/'A-readback-private.npz');B=np.load(N/'B-readback-private.npz');native={x:load(N/f'{x}-receipt.json') for x in 'AB'};assert all(len(v['nativePoseRows'])==6 for v in native.values())
 for k,v in native.items():
  for row in v['nativePoseRows']:
   assert len(row['renders'])==2 and all(S.sha(N/a['file'])==a['sha256'] for a in row['renders'])
 lib=ctypes.CDLL(str(raster.resolve()));lib.draw.restype=None;size=320
 rows=[];imgs={}
 for ri,row in enumerate(data['rows']):
  name=row['clip'];act=next(x for x in j['animations'] if x['name']==name);M=S.pose(j,b,act,row['time']);w=row['actualBakedWeight'];out={};mes={}
  for arm,Z in [('A',A),('B',B)]:
   ms={};mes[arm]={};nr=native[arm]['nativePoseRows'][ri];assert nr['clip']==name
   for ni in (190,192):
    aa,F,_,g,_,_=support(j,b,rest,ni);sel=g>0;k=j['nodes'][ni]['name'];_,_,pr=S.geom(q,d,ni);D=S.acc(q,d,pr['targets'][0]['POSITION']);P0=aa['POSITION'].astype(float)
    attrs=dict(aa);attrs['POSITION']=P0+(w if arm=='B' else 0.)*D;PP,_=S.deform(j,b,M,ni,attrs)
    actual=glb_axes(Z[f'{name}_{k}_P']);I=Z[f'{name}_{k}_I'];assert np.array_equal(F,I)
    err=np.linalg.norm(PP[sel]-actual[sel],axis=1);errAll=np.linalg.norm(PP-actual,axis=1);assert len(PP)==len(actual);po=nr['poses'][k]
    assert po['actualVertices']==len(PP) and po['actualTriangles']==len(F) and po['vertexGroups']==158 and po['armatureModifiers']==1
    eweight=abs(po['actualMorphWeight']-(w if arm=='B' else 0.))
    ms[k]=dict(localNativeRawMaxMm=float(err.max()*1000),allRawMaxMm=float(errAll.max()*1000),actualWeight=float(po['actualMorphWeight']),weightError=float(eweight),actualIndicesExact=True,sourceNoChangeOutside=bool(not np.any(D[~sel])))
    mes[arm][k]=(actual,I,sel)
   for k in ('Torso','Coat'):
    if arm=='B':
     aa=mes['A'][k];bb=mes['B'][k];delta=np.linalg.norm(aa[0]-bb[0],axis=1);ms[k]['sameNativeUnchangedOutsideMaxMm']=float(delta[~aa[2]].max()*1000)
   out[arm]=ms
   for mode in ('skin','dressed'):
    depth=np.full((size,size),-np.inf,np.float64);image=np.full((size,size,3),[28,34,45],np.uint8)
    for k in (('Torso',) if mode=='skin' else ('Torso','Coat')):
     pp,ff,_=mes[arm][k];clay(lib,pp,ff,row['camera'],depth,image)
    imgs[arm,mode]=Image.fromarray(image);imgs[arm,mode,'mask']=np.isfinite(depth)
  sil={}
  for mode in ('skin','dressed'):
   ma,mb=imgs['A',mode,'mask'],imgs['B',mode,'mask'];sil[mode]=dict(A=int(ma.sum()),B=int(mb.sum()),intersection=int((ma&mb).sum()),union=int((ma|mb).sum()),gain=int((~ma&mb).sum()),loss=int((ma&~mb).sum()))
   # Public output only ordinary rendered screenshot, not raw depth or coordinates.
   for arm in 'AB':imgs[arm,mode].save(O/f'physical-{arm}-{name}-{mode}.png')
  rows.append(dict(clip=name,actualNative=out,actualProjectionSilhouette=sil))
 # Numeric actual consumer check; source native raw close, exact pose weight and unchanged outside scope.
 gate=all(m['localNativeRawMaxMm']<=.2 and m['weightError']<=1e-6 and m['actualIndicesExact'] and m['sourceNoChangeOutside'] and m.get('sameNativeUnchangedOutsideMaxMm',0.)<.002 for row in rows for ar in row['actualNative'].values() for m in ar.values())
 result=dict(scope='Ordinary supported Blender input/output actual evaluated positions with same frozen bone/morph tracks. Diagnostic z-buffer uses true native readback P/I and geometric normals under same camera, no geometry changes. Separate actual projected silhouette counts no target geometry.',freezeSHA256=S.sha(R/'candidate'/'freeze.json'),nativeReceipts={x:S.sha(N/f'{x}-receipt.json') for x in 'AB'},nativePrivateReadbackHashes={x:S.sha(N/f'{x}-readback-private.npz') for x in 'AB'},actualNativeGate=bool(gate),rawRasterSharedSHA256=S.sha(raster),rows=rows)
 (O/'readback.json').write_text(json.dumps(result,indent=2));print('NATIVE gate',gate,'max local mm',max(m['localNativeRawMaxMm'] for row in rows for ar in row['actualNative'].values() for m in ar.values()),'max unchanged mm',max(m.get('sameNativeUnchangedOutsideMaxMm',0.) for row in rows for ar in row['actualNative'].values() for m in ar.values()))
if __name__=='__main__':main()
