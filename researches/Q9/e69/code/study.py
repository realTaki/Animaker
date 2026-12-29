"""Locked source-native artist revision lineage transfer then exact actual target author field evaluation."""
from neutral import *
from geometry import closest_many
from base.qa.render_views import Camera,raster
from base.qa.strict_crossing_gate import exact
from PIL import Image,ImageDraw,ImageFont
from io import BytesIO
import time,subprocess
YAW=(-65,-35,0,35,65);N=512
def stat(D,idx):
 x=np.linalg.norm(D[idx],axis=1)*1000
 return {'V':len(x),'RMSMM':float(np.sqrt(np.mean(x*x)))if len(x)else None,'p95MM':float(np.percentile(x,95))if len(x)else None,'maxMM':float(x.max())if len(x)else None}
def physical(P,F,sel):
 z=P[F];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(P,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((area<=1e-14)&sel)))}
def render(g,P,tex,cam,ownerids=None):
 tri=g['T'];ids=np.arange(len(tri))if ownerids is None else ownerids
 h,b,dep=raster(cam(P),tri[ids],cam.size,one_sided=False);ok=h>=0;rgb=np.full((N,N,3),240,np.uint8)
 u=np.einsum('ni,nij->nj',b[ok],g['UV'][ids[h[ok]]]);x=np.clip(np.floor(u[:,0]*tex.shape[1]).astype(int),0,tex.shape[1]-1);y=np.clip(np.floor((1-u[:,1])*tex.shape[0]).astype(int),0,tex.shape[0]-1);rgb[ok]=tex[y,x,:3]
 return rgb,ok
def comp_owner(g,cids):
 cc=components(g['P'],g['F']);start=np.r_[0,np.cumsum([len(x)-2 for x in g['F']])];return np.sort(np.concatenate([np.arange(start[f],start[f+1])for k in cids for f in cc[k]['rawFaceIndices']]))
def board(out,imgs,rows,kind):
 yaws=(0,35);n=225;rh=225;im=Image.new('RGB',(6*(n+7)+16,75+len(rows)*(rh+45)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual native Akane F creator revision — '+kind,font=font(20),fill='#263849')
 for j,y in enumerate(yaws):
  for k,a in enumerate(('T','A','B')):d.text((9+(j*3+k)*(n+7),41),f'{y:+d}° '+{'T':'author 1.1','A':'closest','B':'lineage graph'}[a],font=font(15),fill='#263849')
 for j,(k,r)in enumerate(rows.items()):
  v=75+j*(rh+45);d.text((9,v),f"{k} | source-supported unknown RMS mm {r['A']['supportedActiveGroup']['RMSMM']:.3f}/{r['B']['supportedActiveGroup']['RMSMM']:.3f}",font=font(15),fill='#263849')
  for i,y in enumerate(yaws):
   for p,a in enumerate(('T','A','B')):im.paste(Image.fromarray(imgs[k,y,a,kind]).resize((n,n),Image.Resampling.LANCZOS),(9+(i*3+p)*(n+7),v+22))
 fn=out/f'actual-{kind}-board.jpg';im.save(fn,quality=92);return hf(fn)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],check=True,cwd=D);start=time.monotonic();A,B,texbytes=known_source();a=mesh_data(A)['Body'];g=neutral(B);P=g['P'];F=g['T'];q=json.loads((D/'source-neutral-attributes.json').read_text());assert attrs(g)==q['sourceOriginalTargetNeutralAttributes']
 U,i,di,supported,gs=groups(g,a['P']);assert U.sum()==76 and supported.sum()==39;scope=scope_geometry(g,a,i,gs);assert scope==q['actualSelectedKeyKnownSourceSupportAndCameraScope']
 sites=cKDTree(a['P']).query_ball_point(P[~U],1e-6);ds=np.stack([a['shapes'][k]for k in KEYS]);assert all(np.array_equal(ds[:,x],np.repeat(ds[:,x[:1]],len(x),axis=1))for x in sites)
 unknown=np.flatnonzero(U);t=time.monotonic();tris,bary,h,dist=closest_many(a['P'],a['T'],P[U]);assert np.isfinite(bary).all() and np.max(abs(bary.sum(1)-1))<1e-10 and bary.min()>=-1e-10 and np.max(np.linalg.norm(h-np.einsum('ni,nij->nj',bary,a['P'][a['T'][tris]]),axis=1))<1e-10
 sec=time.monotonic()-t;fd=D/'frozen';fd.mkdir(exist_ok=False);frec={'actualSourceOldFBX':sha(A),'actualSourceNewFBX':sha(B),'actualTargetNeutralAttrs':attrs(g),'actualSourceNeutralQualificationSHA':hf(D/'source-neutral-attributes.json'),'protocolSHA':hf(D/'protocol.md'),'actualSharedClosest76QueriesSec':sec,'actualSupportedGraphUnknownRows':int(supported.sum()),'actualUnsupportedExactFallbackRows':int((U&~supported).sum()),'knownRetainedRows':int((~U).sum()),'actualSourceTargetTruthNotAccessed':True,'cases':{}}
 for key in KEYS:
  d=a['shapes'][key];assert ah(d)==q['actualKnownOriginalSourceShapesSHA'][key]
  da=d[i].copy();da[U]=np.einsum('ni,nij->nj',bary,d[a['T'][tris]]);db=da.copy();worst=0.
  for r in gs:
   if not len(r['b']):continue
   rhs=r['B']@da[r['b']];x=np.linalg.solve(r['J'],rhs);res=float(np.max(abs(r['J']@x-rhs))/max(float(np.max(np.diag(r['J']))),1));worst=max(worst,res);assert res<=1e-10 and np.all(x>=da[r['b']].min(0)-1e-12)and np.all(x<=da[r['b']].max(0)+1e-12);db[r['u']]=x
  assert np.array_equal(da[~U],db[~U])and np.array_equal(da[U&~supported],db[U&~supported])and np.isfinite(da).all()and np.isfinite(db).all()
  rec={'sourceKnownRetainedExact':True,'unsupportedFallbackExact':True,'maximumNormalizedGraphResidualM':worst,'fixedActiveGroup':scope[key]['activeSupportedUnknownRows'],'arms':{}}
  for arm,z in [('A',da),('B',db)]:
   fn=fd/f'{key}-{arm}-delta.npy';np.save(fn,z);assert np.array_equal(z,np.load(fn));rec['arms'][arm]={'originalFieldNPYSHA':hf(fn),'actualDPArraySHA':ah(z)}
  frec['cases'][key]=rec
 wr(fd/'freeze.json',frec);print('actual freeze SHA',hf(fd/'freeze.json'),flush=True)
 # Actual independent author revised shape deltas accessible here only after original frozen candidate file readback.
 truth=mesh_data(B)['Body'];assert all(np.array_equal(g[x],truth[y])for x,y in [('P','P'),('T','T'),('UV','TU'),('N','TN')]);assert len(g['skin'])==len(truth['skin'])and all(x[0]==y[0] and np.array_equal(x[1],y[1])and np.array_equal(x[2],y[2])for x,y in zip(g['skin'],truth['skin']))
 tex=np.array(Image.open(BytesIO(texbytes)).convert('RGBA'));assert np.all(tex[:,:,3]==255)
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();rows={};ims={}
 center=(P.max(0)+P.min(0))/2;span=1.2*np.ptp(P,axis=0).max();allmask=np.ones(len(P),bool)
 for key,fr in frec['cases'].items():
  td=truth['shapes'][key];assert np.isfinite(td).all();dz={}
  for arm in ('A','B'):
   fn=fd/f'{key}-{arm}-delta.npy';assert hf(fn)==fr['arms'][arm]['originalFieldNPYSHA'];d=np.load(fn);assert ah(d)==fr['arms'][arm]['actualDPArraySHA'];dz[arm]=d
  am={k:np.linalg.norm(d,axis=1)>.00005 for k,d in {'T':td,**dz}.items()};group=np.array(fr['fixedActiveGroup']);sc=np.zeros(len(P),bool);sc[group]=True
  active=am['T']|am['A']|am['B'];sel=(active|U)[F].any(1);qual=bool((am['T']&sc).any() and np.linalg.norm(td,axis=1).max()>.0002);row={'actualAuthorTargetDPSHA':ah(td),'actualAuthorTargetNativeActiveV':int(am['T'].sum()),'sourceTargetTrueActiveSupportedV':int((am['T']&sc).sum()),'sourceActualTargetKeyQualifiedGeometry':qual,'strictNativeSelectedT':int(sel.sum()),'sourceTruePhysical':{},'views':{}}
  for arm,d in dz.items():
   z=d-td;row[arm]={'supportedActiveGroup':stat(z,group),'allNativeActiveUnion':stat(z,active),'retained':stat(z,~U),'supported39':stat(z,supported),'unsupported37':stat(z,U&~supported),'allNew76':stat(z,U),'newActiveUnion':stat(z,U&active),'allNativeV':stat(z,allmask),'physical':{},'views':{}}
  for w in (.5,1.):
   T=P+td*w;ts=physical(T,F,sel);row['sourceTruePhysical'][str(w)]={k:len(v)for k,v in ts.items()}
   for arm,d in dz.items():
    Q=P+d*w;qr=physical(Q,F,sel);row[arm]['physical'][str(w)]={k:{'nativeTargetCount':len(ts[k]),'candidateCount':len(v),'new':len(v-ts[k]),'missing':len(ts[k]-v),'newOriginalNativeIDs':sorted(v-ts[k])}for k,v in qr.items()}
  ids=comp_owner(g,scope[key]['nativeNeutralComponentIDs']);elig=[];localcenter=scope[key]['nativeLocalCenter'];localspan=scope[key]['nativeLocalSpan']
  for y in YAW:
   v={};view={};cam=Camera(localcenter,localspan,y,0,(N,N));cn=Camera(center,span,y,0,(N,N));n,nn=render(g,P,tex,cam)
   for arm,d in {'T':td,**dz}.items():
    Q=P+d;full,fm=render(g,Q,tex,cn);local,lm=render(g,Q,tex,cam);_,im=render(g,Q,tex,cam,ids)
    for kind,a0 in [('full',full),('local',local)]:
     fn=dest/f'{key}-{arm}-{y:+d}-{kind}.png';Image.fromarray(a0).save(fn);view.setdefault(arm,{})[kind+'SHA']=hf(fn);ims[key,y,arm,kind]=a0
    v[arm]=(full,fm,local,lm,im);view[arm]['actualSourceIsolatedComponentPixels']=int(im.sum())
   t,tm,l,lm,ti=v['T'];tc=abs(l.astype(np.int16)-n.astype(np.int16)).max(2)>4;view['actualSourceChangedLocalPixels']=int(tc.sum())
   if tc.sum()>=30:elig.append(y)
   for arm in ('A','B'):
    a,am_,b,bm,ii=v[arm];ac=abs(b.astype(np.int16)-n.astype(np.int16)).max(2)>4;z=tc|ac;view[arm].update({'localChangedUnionRGBL1':float(abs(l.astype(np.int16)-b.astype(np.int16))[z].mean()/255)if z.any()else 0.,'localIsolatedIoU':float((ti&ii).sum()/max(1,(ti|ii).sum())),'fullSilhouetteIoU':float((tm&am_).sum()/max(1,(tm|am_).sum())),'fullRGBL1':float(abs(t.astype(np.int16)-a.astype(np.int16)).mean()/255)})
    row[arm]['views'][str(y)]=view[arm]
   row['views'][str(y)]=view
  row['eligibleActualLocalYaws']=elig;row['sourceActualTargetQualified']=bool(qual and len(elig)>=3)
  for arm in ('A','B'):
   r=row[arm];v=[r['views'][str(y)]for y in elig];r['meanEligibleLocalRGBL1']=float(np.mean([z['localChangedUnionRGBL1']for z in v]))if v else None;r['meanEligibleLocalIsolatedIoU']=float(np.mean([z['localIsolatedIoU']for z in v]))if v else None
   r['novelStrictOccurrences']=sum(v['strict']['new']for v in r['physical'].values());r['novelDegenerateOccurrences']=sum(v['degenerate']['new']for v in r['physical'].values())
   x,z=r['supportedActiveGroup'],r['allNativeActiveUnion'];gate={'sourceQualified':row['sourceActualTargetQualified'],'supportedRMSP95':x['RMSMM']<=.5 and x['p95MM']<=1,'allNativeActiveRMSP95':z['RMSMM']<=1 and z['p95MM']<=2,'physicalNoNovelStrictDegenerate':r['novelStrictOccurrences']==0 and r['novelDegenerateOccurrences']==0,'visibleRGBIoU':bool(v and r['meanEligibleLocalRGBL1']<=.03 and r['meanEligibleLocalIsolatedIoU']>=.95),'nativeAttrsAndReadback':True};r['gates']=gate;r['absolutePass']=all(gate.values())
  rows[key]=row;print(key,'qual',row['sourceActualTargetQualified'],'true supported active',row['sourceTargetTrueActiveSupportedV'],[(a,row[a]['supportedActiveGroup']['RMSMM'],row[a]['allNativeActiveUnion']['RMSMM'],row[a]['novelStrictOccurrences'],row[a]['meanEligibleLocalRGBL1'],row[a]['absolutePass'])for a in ('A','B')],flush=True)
 elig=[v for v in rows.values()if v['sourceActualTargetQualified']];s={a:float(np.mean([r[a]['supportedActiveGroup']['RMSMM']for r in elig])) if elig else None for a in ('A','B')};gain=1-s['B']/s['A']if s['A'] is not None and s['A']>1e-12 else None
 rel={'atLeast3Qualified':len(elig)>=3,'meanSupportedRMSGain20PercentAnd005MM':bool(gain is not None and gain>=.2 and s['A']-s['B']>=.05),'perCaseSupportedNoHarm':bool(elig and all(r['B']['supportedActiveGroup']['RMSMM']<=r['A']['supportedActiveGroup']['RMSMM']+.1 for r in elig)),'nativeActiveUnionNoninferior':bool(elig and all(r['B']['allNativeActiveUnion']['RMSMM']<=r['A']['allNativeActiveUnion']['RMSMM']+.1 for r in elig)),'absolutePassCountNoninferior':sum(r['B']['absolutePass']for r in rows.values())>=sum(r['A']['absolutePass']for r in rows.values()),'actualVisibleRGBNoninferior':bool(elig and np.mean([r['B']['meanEligibleLocalRGBL1']-r['A']['meanEligibleLocalRGBL1']for r in elig])<=.005),'actualLocalIsolatedIoUNoninferior':bool(elig and np.mean([r['B']['meanEligibleLocalIsolatedIoU']-r['A']['meanEligibleLocalIsolatedIoU']for r in elig])>=-.01),'novelStrictNonincreasingAll':sum(r['B']['novelStrictOccurrences']for r in rows.values())<=sum(r['A']['novelStrictOccurrences']for r in rows.values()),'BZeroNovelDegenerateAll':all(r['B']['novelDegenerateOccurrences']==0 for r in rows.values())}
 boards={kind:board(out,ims,rows,kind)for kind in ('full','local')};r={'freezeSHA':hf(fd/'freeze.json'),'actualSourceIndependentAuthorNativeReadbackExact':True,'actualFullCameraCenter':center.tolist(),'actualFullCameraSpan':float(span),'cases':rows,'relative':{'gates':rel,'pass':all(rel.values()),'qualifiedKeys':len(elig),'meanSupportedRMSMM':s,'gain':gain,'absolutePassCount':{a:sum(r[a]['absolutePass']for r in rows.values())for a in ('A','B')}},'actualBoardSHA':boards,'elapsedS':time.monotonic()-start,'scope':'Actual author revision source morph field transfer sidecar, independently authored actual new target field reference; .5 linear native diagnostic only, no rig runtime/model export; original native geometry unchanged.'}
 wr(out/'result.json',r);print('actual result SHA',hf(out/'result.json'),r['relative'])
if __name__=='__main__':main()
