from common import *
t0=time.monotonic();j,b,node,pr,a,F,texture=source();P=a['POSITION'].astype(float);N=a['NORMAL'].astype(float);U=a['TEXCOORD_1'].astype(float)
nc,lab=components(len(P),F);assert nc==76
target_f=[];keep=[];meta=[];grids=[]
for k in range(nc):
 v=np.flatnonzero(lab==k);sfi=np.flatnonzero(lab[F[:,0]]==k);f=F[sfi];u=U[v];cols=np.unique(u[:,0]);rows=np.unique(u[:,1]);paint=len(cols)*len(rows)>1
 q={'id':k,'painted':paint,'highVertices':len(v),'highTriangles':len(f),'uvBounds':np.stack([u.min(0),u.max(0)]).tolist()}
 if not paint:
  ff=f.copy();vv=v;grids.append(None)
 else:
  assert len(v)==len(rows)*len(cols) and len(rows)>1 and len(cols)>1
  x=np.searchsorted(cols,u[:,0]);y=np.searchsorted(rows,u[:,1]);grid=np.full((len(rows),len(cols)),-1,int);grid[y,x]=v;assert grid.min()>=0 and len(np.unique(grid))==len(v)
  ix={int(q):(int(yy),int(xx))for yy,rr in enumerate(grid)for xx,q in enumerate(rr)}
  coord=np.array([[ix[int(z)]for z in tr]for tr in f]);assert (np.ptp(coord,axis=1)==1).all()
  cell=coord.min(1);assert len(f)==2*(len(rows)-1)*(len(cols)-1)
  cellid=cell[:,0]*(len(cols)-1)+cell[:,1];assert np.all(np.bincount(cellid)==2)
  d1=U[f][:,1]-U[f][:,0];d2=U[f][:,2]-U[f][:,0];orient=d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0];assert np.all(np.sign(orient)==np.sign(orient[0])) and np.min(abs(orient))>0
  # exact corresponding grid source triangle IDs per cell, stable old diagonal.
  si=np.argsort(cellid,kind='stable');high_cell=sfi[si].reshape(len(rows)-1,len(cols)-1,2)
  rr=np.unique(np.r_[np.arange(0,len(rows),2),len(rows)-1]);cc=np.unique(np.r_[np.arange(0,len(cols),2),len(cols)-1]);lg=grid[np.ix_(rr,cc)];vv=lg.ravel()
  g0=lg[:-1,:-1].ravel();g1=lg[:-1,1:].ravel();g2=lg[1:,1:].ravel();g3=lg[1:,:-1].ravel()
  ff=np.stack([np.stack([g0,g1,g2],1),np.stack([g0,g2,g3],1)],1).reshape(-1,3)
  if orient[0]<0:ff=ff[:,[0,2,1]]
  grids.append({'grid':grid,'highCells':high_cell,'rows':rows,'cols':cols,'lowGrid':lg,'lowRows':rr,'lowCols':cc})
  q.update(rows=len(rows),cols=len(cols),lowRows=len(rr),lowCols=len(cc),sourceUVSizePx=(np.ptp(u,axis=0)*2048).tolist(),min_source_uv_triangle=float(np.min(abs(orient))/2))
 p=P[f];area=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
 q.update(highAreaM2=float(area.sum()),lowVertices=len(vv),lowTriangles=len(ff))
 keep.extend(vv.tolist());target_f.append(ff);meta.append(q)
assert len(np.unique(keep))==len(keep);keep=np.array(sorted(keep));ind=np.full(len(P),-1,int);ind[keep]=np.arange(len(keep))
LF=ind[np.vstack(target_f)];V=P[keep];assert LF.min()>=0
parts=PosedGLB(SOURCE).parts();pall,fall,owner=join(parts);hair_ix=next(i for i,p in enumerate(parts)if p.name=='Hair/0');hids=np.flatnonzero(owner==hair_ix);assert np.array_equal(parts[hair_ix].triangles,F)
# at neutral, compare native world skin-transformed points; raw source normals remain source accessor values. 
world=parts[hair_ix].points
print('raw_vs_world maxMeters',np.abs(world-P).max(),flush=True)
assert np.isfinite(world).all() and world.shape==P.shape
# Loaded neutral world used for geometry-distance/visibility, raw source subset unchanged.
tc=CFG['train_priority'];visible=np.zeros((len(tc['yaw_deg']),nc),int);one=np.array([not p.two_sided for p in parts])[owner]
tof=np.full(len(fall),-1,int);tof[hids]=lab[F[:,0]]
for i,yaw in enumerate(tc['yaw_deg']):
 cam=Camera(tc['center_m'],tc['span_m'],yaw,tc['pitch_deg'],tc['pixels'])
 h,_,_=raster(cam(pall),fall,cam.size,one);vis=tof[np.maximum(h,0)];ok=(h>=0)&(vis>=0)
 visible[i]=np.bincount(vis[ok],minlength=nc)
 print('source actual priority',yaw,int(ok.sum()),flush=True)
for z in meta:z['visiblePixelsInTrain']=visible[:,z['id']].tolist()
G=np.cross(V[LF[:,1]]-V[LF[:,0]],V[LF[:,2]]-V[LF[:,0]])
print('target',len(keep),len(LF), 'degenerate',int((np.linalg.norm(G,axis=1)<1e-12).sum()),flush=True)
# Low triangle geometry could represent existing folds, not a user-art pass; record separate zero-area evidence.
assert np.isfinite(V).all()
np.savez_compressed(D/'target-private.npz',source_vertex_ids=keep,F=LF,source_island=lab,low_island=lab[keep],source_world=world,source_triangle_island=lab[F[:,0]],low_triangle_island=lab[keep[LF[:,0]]],view_visible=visible)
out={'sourceSha256':sha(SOURCE),'protocolSHA':sha(D/'protocol.json'),'targetPrivateSHA':sha(D/'target-private.npz'),'targetPositionSHA':harr(a['POSITION'][keep]),'targetIndexSHA':harr(LF),'coordinateClarificationSHA':sha(D/'prefit-coordinate-clarification.md'),'rawVsWorldMaxM':float(np.abs(world-P).max()),'sourceWorldSHA':harr(world),'actualHighV':len(P),'actualHighT':len(F),'actualLowV':len(keep),'actualLowT':len(LF),'actualLowZeroArea':int((np.linalg.norm(G,axis=1)<1e-12).sum()),'retainedSwatches':25,'paintedIslands':51,'targetControls':{k:harr(v[keep])for k,v in a.items()},'sourceSkin':node['skin'],'sourceMorphs':len(pr.get('targets',[])),'actualVisibilityTrain':visible.tolist(),'islands':meta,'seconds':time.monotonic()-t0}
(D/'target-freeze.json').write_text(json.dumps(out,indent=2)+'\n')
print('TARGET FREEZE',sha(D/'target-freeze.json'),out['actualLowV'],out['actualLowT'],flush=True)
