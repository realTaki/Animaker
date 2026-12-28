"""Fixed held actual readback, intrinsic texture albedo and native normal geometry.
No fitting. Same scene geometry and standard texture slots; actual WebGL board separately."""
from common import *
from scipy.ndimage import binary_erosion
from collections import defaultdict
t0=time.monotonic();freeze=json.loads((D/'candidate-freeze.json').read_text());z=np.load(D/'target-private.npz')
j0,b0,n0,p0,a0,F0,rgb0=source();hi=z['source_triangle_island'];lo=z['low_triangle_island'];ids=z['source_vertex_ids'];LF=z['F'];painted=np.array([v['painted']for v in json.loads((D/'target-freeze.json').read_text())['islands']])
paths={'source':SOURCE,**{k:D/f'{k}-actual.glb'for k in 'ABC'}}
def decode(path):
 j,b=read(path);n=next(n for n in j['nodes']if n.get('name')=='Hair');p=j['meshes'][n['mesh']]['primitives'][0];a={k:acc(j,b,v)for k,v in p['attributes'].items()};F=acc(j,b,p['indices']).reshape(-1,3).astype(int)
 mat=j['materials'][p['material']];t=j['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']];im=j['images'][t['source']];v=j['bufferViews'][im['bufferView']];image=np.asarray(Image.open(io.BytesIO(b[v['byteOffset']:v['byteOffset']+v['byteLength']])).convert('RGB'))
 return a,F,image
model={}
for k,path in paths.items():
 if k!='source':assert sha(path)==freeze['actualArms'][k]['sha256']
 a,F,image=decode(path);model[k]={'attr':a,'F':F,'image':image,'mips':mips(image)}
r=PosedGLB(SOURCE);place=r.world();skin=j0['skins'][n0['skin']];move=np.array([place[j]for j in skin['joints']])@r.array(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
W=a0['WEIGHTS_0'].astype(float);J=a0['JOINTS_0'].astype(int);M=np.einsum('vj,vjab->vab',W/W.sum(1,keepdims=True),move[J]);NW=unit(np.einsum('vab,vb->va',M[:,:3,:3],a0['NORMAL'].astype(float)))
# Full scene winner source and one actual target; other arms actual same positions/indices already frozen.
geometry={}
for k,isl,normal in [('source',hi,NW),('A',lo,NW[ids])]:
 r=PosedGLB(paths[k]);parts=r.parts();P,F,owner=join(parts);hair=next(i for i,p in enumerate(parts)if p.name=='Hair/0');triids=np.flatnonzero(owner==hair)
 local=np.full(len(F),-1,int);local[triids]=np.arange(len(triids))
 assert np.array_equal(parts[hair].triangles,model[k]['F'])
 geometry[k]={'P':P,'F':F,'local':local,'cull':np.array([not p.two_sided for p in parts])[owner],'hairP':parts[hair].points,'hairTri':parts[hair].triangles,'islands':isl,'N':normal}
def image_geometry(key,cam):
 g=geometry[key];hit,bary,_=raster(cam(g['P']),g['F'],cam.size,g['cull'])
 t=g['local'][np.maximum(hit,0)];ok=(hit>=0)&(t>=0);il=np.full(cam.size,-1,int);il[ok]=g['islands'][t[ok]]
 return t,ok,il,bary
def sample_render(key,cam,d):
 t,ok,il,bary=d;g=geometry['source' if key=='source' else 'A'];m=model[key];TF=m['F'];uv=m['attr']['TEXCOORD_1'].astype(float);N=g['N'];xx=cam(g['hairP'])[:,:2]
 # screen-affine derivatives of UV per pixel, standard isotropic max footprint
 p=xx[TF];v=uv[TF];d0=p[:,1]-p[:,0];d1=p[:,2]-p[:,0];u0=v[:,1]-v[:,0];u1=v[:,2]-v[:,0];den=d0[:,0]*d1[:,1]-d0[:,1]*d1[:,0]
 nz=np.abs(den)>1e-10
 dux=np.divide(d1[:,1,None]*u0-d0[:,1,None]*u1,den[:,None],out=np.zeros_like(u0),where=nz[:,None]);duy=np.divide(-d1[:,0,None]*u0+d0[:,0,None]*u1,den[:,None],out=np.zeros_like(u0),where=nz[:,None])
 lod=np.log2(np.maximum(np.maximum(np.linalg.norm(dux,axis=1),np.linalg.norm(duy,axis=1))*m['image'].shape[0],1))
 ft=TF[t[ok]];bw=bary[ok];U=np.einsum('ij,ijk->ik',bw,uv[ft]);normal=unit(np.einsum('ij,ijk->ik',bw,N[ft]));pix=sample_mip(m['mips'],U,lod[t[ok]])
 rgb=np.zeros((*cam.size,3),np.float32);rgb[ok]=srgb(pix).clip(0,1)*255
 nn=np.zeros((*cam.size,3),np.float32);nn[ok]=normal
 return rgb,nn
# UV density and anisotropy, actual posed world area; skip physically degenerate triangles and explicitly count.
def wquant(a,w,q):
 ix=np.argsort(a);a=a[ix];w=w[ix];return [float(np.interp(v,np.cumsum(w)/w.sum(),a))for v in q]
uvreport={}
for k,m in model.items():
 g=geometry['source' if k=='source' else 'A'];P=g['hairP'][m['F']];U=m['attr']['TEXCOORD_1'][m['F']].astype(float)*m['image'].shape[0];l=g['islands'];paint=painted[l]
 d=P[:,1]-P[:,0];e=P[:,2]-P[:,0];a2=np.linalg.norm(np.cross(d,e),axis=1);u=U[:,1]-U[:,0];v=U[:,2]-U[:,0];uv2=u[:,0]*v[:,1]-u[:,1]*v[:,0];valid=paint&(a2>1e-12)&(abs(uv2)>1e-12)
 dd=np.linalg.norm(d,axis=1);xx=np.einsum('ij,ij->i',d,e)/np.maximum(dd,1e-20);yy=a2/np.maximum(dd,1e-20)
 jac=np.stack([u/np.maximum(dd[:,None],1e-20),(v-u*(xx/np.maximum(dd,1e-20))[:,None])/np.maximum(yy[:,None],1e-20)],2)
 ss=np.linalg.svd(jac[valid],compute_uv=False);density=np.sqrt(np.abs(uv2[valid])/a2[valid])
 uvreport[k]={'actualTextureSize':list(m['image'].shape[:2]),'physicalDegeneratePaintedTriangles':int((paint&~(a2>1e-12)).sum()),'actualCollapsedPaintedUVTriangles':int((paint&(abs(uv2)<=1e-12)).sum()),'actualIntentionalSwatchTriangles':int((~paint).sum()),'areaWeightedTexelsPerM_p05_50_95':wquant(density,a2[valid],[.05,.5,.95]),'areaWeightedAnisotropy_p50_95':wquant(ss[:,0]/np.maximum(ss[:,1],1e-20),a2[valid],[.5,.95]),'paintedUVAreaPixels2':float(np.abs(uv2[paint]).sum()/2),'actualIslands':[{'id':int(i),'areaM2':float(a2[l==i].sum()/2),'UVAreaPx2':float(abs(uv2[l==i]).sum()/2)}for i in range(len(painted))]}
 print('UV',k,{x:v for x,v in uvreport[k].items()if x!='actualIslands'},flush=True)
# Exact chart rectangles including padding. Native A uses true source atlas layout g=7 at 2048.
U=a0['TEXCOORD_1'].astype(float);lab=z['source_island'];owner_hi=np.full((2048,2048),-1,int)
for k in range(len(painted)):
 q=U[lab==k]*2048
 if painted[k]:
  x,y=np.rint(q.min(0)-.5).astype(int);X,Y=np.rint(q.max(0)+.5).astype(int)
 else:
  x,y=np.rint(q[0]-2).astype(int);X,Y=x+4,y+4
 s=(slice(y-7,Y+7),slice(x-7,X+7));assert min(x,y)>=7 and max(X,Y)<=2041;assert np.all(owner_hi[s]<0);owner_hi[s]=k
def halve_owner(o):
 x=o.reshape(o.shape[0]//2,2,o.shape[1]//2,2);q=x[:,0,:,0];return np.where(np.all(x==q[:,None,:,None],axis=(1,3)),q,-2)
ownA=halve_owner(owner_hi);ownB=np.load(D/'atlas-layout-private.npz')['owner']
def footprint(k,own):
 m=model[k];uv=m['attr']['TEXCOORD_1'];comp=z['low_island'];out=[]
 for level in range(3):
  if level:own=halve_owner(own)
  cnt=0;miss=0;delta=[]
  for island in np.flatnonzero(painted):
   q=uv[comp==island];lower=q.min(0);upper=q.max(0);T=np.linspace(0,1,128)
   line=np.vstack([np.c_[lower[0]+T*(upper[0]-lower[0]),np.repeat(lower[1],len(T))],np.c_[lower[0]+T*(upper[0]-lower[0]),np.repeat(upper[1],len(T))],np.c_[np.repeat(lower[0],len(T)),lower[1]+T*(upper[1]-lower[1])],np.c_[np.repeat(upper[0],len(T)),lower[1]+T*(upper[1]-lower[1])]])
   p=line*len(own)-.5;ij=np.floor(p).astype(int)
   # Tensor footprint at pixel-centre bilinear, include all four neighbours conservatively.
   q=np.array([own[np.clip(ij[:,1]+dy,0,len(own)-1),np.clip(ij[:,0]+dx,0,len(own)-1)] for dy in (0,1)for dx in (0,1)])
   bad=(q!=island).any(0);miss+=int(bad.sum());cnt+=len(bad)
   if bad.any():
    # Compare actual mip sample to nearest own-chart mip center. This is a visible colour-risk proxy, not true bleed isolation.
    safe=np.argwhere(own==island)
    if len(safe):
     from scipy.spatial import cKDTree
     near=cKDTree(safe).query(p[bad][:,::-1])[1];uvsafe=(safe[near][:,::-1]+.5)/len(own)
     actual=sample_bilin(m['mips'][level],line[bad]);ref=sample_bilin(m['mips'][level],uvsafe)
     delta.extend(np.abs(srgb(actual)-srgb(ref)).mean(1)*255)
  out.append({'mip':level,'edgeSamples':cnt,'unsafeFootprintCount':miss,'unsafeRate':miss/cnt,'unsafeColourRiskMAE255':float(np.mean(delta))if delta else None})
 return out
pad={k:footprint(k,ownA if k=='A' else ownB)for k in 'ABC'}
print('padding',pad,flush=True)
# True held cameras and actual source/target depth+semantic pixel masks. Raw source/albedo outputs for audit only.
held=CFG['held_views'];rows=[];masks={};imgs={}
for kind,roster in [('full',held['yaw_pitch_deg']),('closeup',held['closeup_yaw_pitch_deg'])]:
 conf=held[kind]
 for i,(yaw,pitch)in enumerate(roster):
  key=f'{kind}-{i}';cam=Camera(conf['center_m'],conf['span_m'],yaw,pitch,conf['pixels']);ss=image_geometry('source',cam);tt=image_geometry('A',cam)
  source_mask=ss[1];target_mask=tt[1];sp=source_mask&painted[np.maximum(ss[2],0)];tp=target_mask&painted[np.maximum(tt[2],0)]
  cm=sp&tp&(ss[2]==tt[2]);safe=binary_erosion(cm,iterations=2)
  src_erode=binary_erosion(sp,iterations=2)
  col,normal=sample_render('source',cam,ss)
  r={'view':key,'camera':cam.describe(),'commonPaintedPixelCount':int(safe.sum()),'commonCoverageOfSourcePainted':float(safe.sum()/max(1,src_erode.sum())),'rawSourcePaintedPixels':int(sp.sum()),'rawTargetPaintedPixels':int(tp.sum()),'hairSilhouetteIoU':float((source_mask&target_mask).sum()/(source_mask|target_mask).sum()),'paintedCommonMaskSHA':harr(safe),'arms':{}}
  imgs[key]={}
  for k in 'ABC':
   co,no=sample_render(k,cam,tt)
   err=np.abs(co[safe]-col[safe]);deg=np.rad2deg(np.arccos(np.clip((no[safe]*normal[safe]).sum(1),-1,1)))
   r['arms'][k]={'albedoChannelMAE255':float(err.mean()),'albedoPixelP95MAE255':float(np.percentile(err.mean(1),95)),'authoredNormalAngularMeanDegrees':float(deg.mean()),'authoredNormalAngularP95Degrees':float(np.percentile(deg,95))}
   imgs[key][k]=co.astype(np.uint8)
  imgs[key]['source']=col.astype(np.uint8)
  # preserve actual common semantic mask and winner IDs, no raw original texture publication.
  masks[key]=safe;rows.append(r);print('held',key,r['commonCoverageOfSourcePainted'], [round(r['arms'][k]['albedoChannelMAE255'],4)for k in 'ABC'],flush=True)
np.savez_compressed(D/'held-common-private.npz',**masks)
areas=np.array([r['commonPaintedPixelCount']for r in rows]);aggregate={k:{x:float(np.average([r['arms'][k][x]for r in rows],weights=areas))for x in ('albedoChannelMAE255','authoredNormalAngularMeanDegrees')}for k in 'ABC'}
coverage=float(np.sum(areas)/sum(r['commonPaintedPixelCount']/r['commonCoverageOfSourcePainted']for r in rows))
gates={'B_packing_5_percent':aggregate['B']['albedoChannelMAE255']<=.95*aggregate['A']['albedoChannelMAE255'],'C_transfer_5_percent':aggregate['C']['albedoChannelMAE255']<=.95*aggregate['B']['albedoChannelMAE255'],'B_no_held_regression':all(r['arms']['B']['albedoChannelMAE255']<=r['arms']['A']['albedoChannelMAE255']+max(.1*r['arms']['A']['albedoChannelMAE255'],.5)for r in rows),'C_no_held_regression':all(r['arms']['C']['albedoChannelMAE255']<=r['arms']['B']['albedoChannelMAE255']+max(.1*r['arms']['B']['albedoChannelMAE255'],.5)for r in rows),'common_coverage_gte70':coverage>=.70}
out={'scope':'Fixed held visible same actual hair chart, CPU standard GLB readback intrinsic color from actual texture (same shared mip filter, no lighting), source and candidate triangle depth/coverage; actual consumer board separately. Not full art.','actualCandidateFreezeSHA':sha(D/'candidate-freeze.json'),'UV':uvreport,'actualMipEdgeFootprint':pad,'heldRows':rows,'aggregateCommonPxWeighted':aggregate,'commonCoverage':coverage,'gates':gates,'heldMaskSHA256':sha(D/'held-common-private.npz'),'seconds':time.monotonic()-t0}
(D/'evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
print('AGGREGATE',aggregate,coverage,gates,flush=True)
