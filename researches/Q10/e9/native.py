"""Read exact user-owned native glTF using pinned ordinary pose evaluator, raster and ray proof."""
from pathlib import Path
import json,hashlib,sys,subprocess,time,numpy as np
from scipy import ndimage as ndi
D=Path(__file__).parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
S=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
Q=json.load(open(D/'source-qualification.json'));M=256;HSPAN=1.8;EPS=.00005;MIN_FACING=.25
def unit(x):
 x=np.asarray(x,float);return x/np.linalg.norm(x)
def lightaxes(d):
 d=unit(d);r=unit(np.cross([0,1,0],d));u=np.cross(d,r);return r,u,d
def prepare(g,source,case,cam,light,work):
 t0=time.monotonic();work.mkdir(exist_ok=False,parents=True)
 groups={x['partName']:x for x in source['actualSemanticGroups']}
 parts=g.parts(clip=case.get('clip'),time=case.get('time',0),morphs=case.get('morphs',{}))
 assert len(parts)==len(groups) and set(groups)=={p.name for p in parts}
 tris=[];own=[];two=[];ranges=[];offset=0
 for p in parts:
  a=groups[p.name];assert len(p.triangles)==a['actualT'] and len(p.points)==a['actualV'] and p.two_sided==a['originalDoubleSided'] and np.isfinite(p.points).all()
  n=len(p.triangles);tris.append(p.points[p.triangles]);own.append(np.full(n,a['ownerID'],dtype=np.uint32));two.append(np.full(n,p.two_sided,dtype=np.uint8));ranges.append((a['ownerID'],offset,offset+n));offset+=n
 tri=np.concatenate(tris);owner=np.concatenate(own);side=np.concatenate(two)
 tri.tofile(work/'tri.bin');owner.tofile(work/'owner.bin');side.tofile(work/'twosided.bin');skin=next(x['ownerID']for x in groups.values()if x['group']=='skin');r,u,d=lightaxes(light);H=source['actualHeadSkinHeightM'];target=np.asarray(cam['target'])
 assert np.isclose(np.linalg.det(np.stack([r,u,d])),1.)
 vals=[len(tri),skin,cam['fineResolution'],M,cam['spanM'],H*HSPAN,*target,*cam['right'],*cam['up'],*cam['towardCamera'],*target,*r,*u,*d]
 (work/'config.txt').write_text(' '.join(str(x)for x in vals)+'\n')
 tprep=time.monotonic()-t0;t0=time.monotonic();stdout=subprocess.check_output([str(D/'raster'),str(work)],text=True).strip();trun=time.monotonic()-t0
 return {'actualNativeT':len(tri),'actualNativeSourceOwnerRows':len(parts),'actualSkinOwner':skin,'actualNativePosedTriangleBytesSHA256':S(work/'tri.bin'),'actualNativeOwnerBytesSHA256':S(work/'owner.bin'),'actualCasterAllOpaqueTwoSidedDepth':True,'actualLightAxes':{'right':r.tolist(),'up':u.tolist(),'towardLight':d.tolist(),'spanM':H*HSPAN,'resolution':M,'texelM':H*HSPAN/M,'target':target.tolist()},'actualNativePrepareSeconds':tprep,'actualRasterAndIndependentReferenceSeconds':trun,'actualRasterLog':stdout,'actualRawReceiptSHA256':{p.name:S(p)for p in work.glob('*.bin')}}
def observed(work,source,cam,native_frame):
 a=np.load(native_frame);owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int);v=a['depth'].astype(float);z=v[:,:,0]/256+v[:,:,1]/65536+v[:,:,2]/16777216+v[:,:,3]/(255*16777216);depth=cam['near']+z*(cam['far']-cam['near'])
 skin=next(x['ownerID'] for x in source['actualSemanticGroups']if x['group']=='skin')
 e=np.fromfile(work/'eye-owner.bin','<u4').reshape(owner.shape);dp=np.fromfile(work/'eye-depth.bin','<f8').reshape(owner.shape);rows=np.fromfile(work/'rays.bin','<f8').reshape(-1,16);xy=rows[:,:2].astype(int);xx,yy=xy.T
 safe=ndi.binary_erosion(owner==skin,iterations=2);err=np.zeros(owner.shape);common=safe&(e==skin);err[common]=abs(3-dp[common]-depth[common]);good=common&(err<=.00030)
 valid=good[yy,xx]&(rows[:,9]>=MIN_FACING)
 truth=(rows[:,10]-rows[:,6])>EPS;hairids=[x['ownerID']for x in source['actualSemanticGroups']if x['group']=='hair'];hair=truth&np.isin(rows[:,11],hairids)
 n=len(rows);cn=int(common.sum());sn=int(safe.sum());gn=int(good.sum());actual={
 'actualNativeObservedSkinInteriorPx':sn,'actualNativeCameraMatchedSkinPx':cn,'actualNativeDepthAlignedPx':gn,'actualNativeAlignedRatio':gn/sn if sn else 0,'actualCommonDepthP95MM':float(np.percentile(err[common],95)*1e3)if cn else None,
 'actualCommonDepthMaxMM':float(err[common].max()*1e3)if cn else None,'actualDirectReceiverRays':n,'actualQualifiedVisibleFacingPx':int(valid.sum()),'actualDirectShadowPx':int((valid&truth).sum()),'actualDirectHairOwnedShadowPx':int((valid&hair).sum()),'actualDirectUnshadowedPx':int((valid&~truth).sum()),'actualRayCandidateCountP50P95':np.percentile(rows[:,13],[50,95]).tolist()}
 return a,rows,valid,truth,hair,actual
def brute_witness(work,cam,prep,rows,valid,truth,hair,source):
 # Independent vectorized Moller-Trumbore in 3D ray space, no bins / projection raster.
 # Check exact highest forward intersection, and hair/visible receiver support.
 tri=np.fromfile(work/'tri.bin','<f8').reshape(-1,3,3);owners=np.fromfile(work/'owner.bin','<u4');d=np.asarray(prep['actualLightAxes']['towardLight']);a,b,c=tri.transpose(1,0,2);e1=b-a;e2=c-a;v=np.cross(d,e2);det=(e1*v).sum(1);ok=abs(det)>1e-14;inv=np.divide(1.,det,where=ok,out=np.zeros_like(det));rng=np.random.default_rng(20261229);res=[]
 for label,mask in [('hair',valid&hair),('other_shadow',valid&truth&~hair),('lit',valid&~truth)]:
  idx=np.flatnonzero(mask);idx=rng.choice(idx,min(12,len(idx)),replace=False)if len(idx)else []
  for i in idx:
   row=rows[i];x,y,z=row[:3];p=np.asarray(cam['target'])+((x+.5-cam['fineResolution']/2)*cam['spanM']/cam['fineResolution'])*np.asarray(cam['right'])+((cam['fineResolution']/2-y-.5)*cam['spanM']/cam['fineResolution'])*np.asarray(cam['up'])+z*np.asarray(cam['towardCamera'])
   t=p-a;u=(t*v).sum(1)*inv;w=np.cross(t,e1);vv=(w*d).sum(1)*inv;dist=(w*e2).sum(1)*inv
   accept=ok&(u>=-1e-10)&(vv>=-1e-10)&(u+vv<=1+1e-10);accept[int(row[3])]=False
   candidates=np.flatnonzero(accept&(dist>EPS));j=int(candidates[np.argmax(dist[candidates])])if len(candidates)else -1
   expect=bool(truth[i]);match=expect==(j>=0);err=float(abs(dist[j]-(row[10]-row[6]))*1000)if j>=0 else None
   owner=int(owners[j])if j>=0 else 0
   res.append({'group':label,'pixel':[int(x),int(y)],'exactShadowMatch':bool(match),'actualRayHitDepthDeltaMm':err,'actualSourceOwnerMatch':bool(j<0 or owner==int(row[11])),'actualSourceFacetMatch':bool(j<0 or j==int(row[12]))})
 return res
