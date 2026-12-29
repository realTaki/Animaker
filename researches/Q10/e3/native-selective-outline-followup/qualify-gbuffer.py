"""Independent exact native CPU ray/source comparison to actual ordinary G-buffer rest render."""
from pathlib import Path
import json,hashlib,sys,numpy as np
from scipy.ndimage import minimum_filter,maximum_filter
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest();q=json.load(open(D/'source-qualification.json'));rec=json.load(open(D/'qualify-render/receipt.json'))
def decode(a):
 owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int)
 z=a['depth'].astype(float);dep=z[:,:,0]/256+z[:,:,1]/65536+z[:,:,2]/16777216+z[:,:,3]/(255*16777216)
 n=a['normal'][:,:,:3].astype(float)/127.5-1.;l=np.linalg.norm(n,axis=-1);n/=np.maximum(l[...,None],1e-20)
 return owner,dep,n,l
def point_ray(p,F,sx,sy,camera,side):
 t=np.array(camera['target']);right=np.array(camera['right']);up=np.array(camera['up']);d=np.array(camera['towardCamera']);S=camera['fineResolution'];span=camera['spanM'];Q=(p-t)@np.stack([right,up,d],1);Q[:,0]=Q[:,0]*S/span+S/2;Q[:,1]=-Q[:,1]*S/span+S/2;X=Q[F];A,B,C=X.transpose(1,0,2);u=B-A;v=C-A;x=sx+.5-A[:,0];y=sy+.5-A[:,1];det=u[:,0]*v[:,1]-u[:,1]*v[:,0];good=abs(det)>1e-10;beta=np.divide(x*v[:,1]-y*v[:,0],det,out=np.zeros(len(det)),where=good);gamma=np.divide(u[:,0]*y-u[:,1]*x,det,out=np.zeros(len(det)),where=good);good&=(beta>=-1e-6)&(gamma>=-1e-6)&(1-beta-gamma>=-1e-6)
 N=np.cross(p[F[:,1]]-p[F[:,0]],p[F[:,2]]-p[F[:,0]]);N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-30);face=N@d
 if not side:good&=face>0
 zs=A[:,2]+beta*u[:,2]+gamma*v[:,2];idx=np.flatnonzero(good)
 if not len(idx):return None
 j=int(idx[np.argmax(zs[idx])]);N0=N[j]*(-1 if face[j]<0 else 1);return float(3-zs[j]),N0@np.stack([right,up,d],1),j
out={}
for k in rec['records']:
 role=k['role'];s=q['roles'][role];a=np.load(D/'qualify-render'/f'{k["id"]}.npz');assert sha(D/'qualify-render'/f'{k["id"]}.npz')==rec['actualFrameNPZSHA256'][k['id']]
 owner,dep,N,normalLength=decode(a);m=owner>0;cam=k['actualCamera'];ids={x['ownerID']:x for x in s['actualSemanticGroups']};actualIDs=set(np.unique(owner).tolist())-{0};known=actualIDs<=set(ids)
 depthMask=dep<.999;bg=a['color'][~m,:3];bggood=bool(np.all(bg==[247,244,238]))
 g=PosedGLB(s['path']);parts={p.name:p for p in g.parts()};safe=m&(minimum_filter(owner,size=3)==maximum_filter(owner,size=3));rng=np.random.default_rng(20261229);obs=[]
 for group,limit in [('skin',20),('hair',20),('optical',20),('mouth',10),('ear',8),('authored-detail',8),('context',16)]:
  yy,xx=np.where(safe&np.isin(owner,[u['ownerID']for u in ids.values()if u['group']==group]));sel=rng.choice(len(xx),min(len(xx),limit),replace=False)if len(xx)else []
  for j in sel:
   x,y=int(xx[j]),int(yy[j]);z=ids[int(owner[y,x])];p=parts[z['partName']];w=point_ray(p.points,p.triangles,x,y,cam,z['originalDoubleSided']);d=cam['near']+dep[y,x]*(cam['far']-cam['near'])
   if w is None:obs.append({'group':group,'pixel':[x,y],'owner':z['nativeNode'],'qualified':False});continue
   true,nn,face=w;dot=float(N[y,x]@nn)
   obs.append({'group':group,'pixel':[x,y],'owner':z['nativeNode'],'actualNativeFace':face,'actualDepthErrorMm':abs(d-true)*1000,'normalDot':dot,'qualified':True})
 vals=[v for v in obs if v['qualified']];md=max(v['actualDepthErrorMm']for v in vals)if vals else None;mn=min(v['normalDot']for v in vals)if vals else None
 p0={'actualAllDecodedIDsKnown':bool(known),'actualOwnerDepthMaskXOR':int(np.count_nonzero(m!=depthMask)),'actualNativeForegroundPixels':int(m.sum()),'actualExactStockBackgroundAtOwnerZero':bggood,'actualVisibleNormalLengthMinMax':[float(normalLength[m].min()),float(normalLength[m].max())],'actualDistinctVisibleOwners':len(actualIDs),'actualNativeRaySamples':len(obs),'actualQualifiedRaySamples':len(vals),'actualNativeMaxDepthErrorMm':md,'actualNativeMinNormalDot':mn,'qualificationPass':bool(known and (m==depthMask).all()and bggood and len(vals)==len(obs)and len(obs)>=60 and md<=1 and mn>=.95),'actualVisibleProtectedPixels':int(np.isin(owner,[u['ownerID']for u in ids.values()if u['protected']]).sum()),'actualNativeRayWitnesses':obs}
 out[role]=p0;print(role,{k:v for k,v in p0.items()if k!='actualNativeRayWitnesses'})
r={'scope':'Actual independent CPU direct native rest triangle ray at deterministic observed G-buffer owner pixels, same real camera/pose, no held frames or outline scores. Opaque data qualification only.','actualCaptureReceiptSHA256':sha(D/'qualify-render/receipt.json'),'actualRoles':out,'actualAllQualified':all(z['qualificationPass']for z in out.values())};(D/'gbuffer-qualification.json').write_text(json.dumps(r,indent=2)+'\n')
