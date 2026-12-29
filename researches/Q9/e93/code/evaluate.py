"""Actual original native Hand_M evaluation only after both direct geometric candidates frozen."""
from model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import subprocess,time
def stat(d):
 x=np.linalg.norm(d,axis=1)*1000;return {'V':len(x),'RMSMM':float(np.sqrt(np.mean(x*x)))if len(x)else None,'p95MM':float(np.percentile(x,95))if len(x)else None,'maxMM':float(x.max())if len(x)else None}
def physical(p,F,sel):
 t=p[F];v=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(p,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((v<=1e-14)&sel)))}
def rel(a,b):return {k:{'source':len(v),'candidate':len(b[k]),'new':len(b[k]-v),'removed':len(v-b[k]),'newNativeIDs':sorted(b[k]-v)}for k,v in a.items()}
def angles(p,F,e):
 t=p[F];nn=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);z=np.linalg.norm(nn,axis=1);n=np.divide(nn,z[:,None],out=np.zeros_like(nn),where=z[:,None]>1e-14);a,b=e.T;ok=(z[a]>1e-14)&(z[b]>1e-14)
 h=np.full(len(e),np.nan);h[ok]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[a[ok]],n[b[ok]]),-1,1)));return h
def boundary_edges(P,F):
 e=collections.defaultdict(list)
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,1)):e[tuple(sorted((int(a),int(b))))].append(i)
 return np.asarray([j for (a,b),j in e.items()if len(j)==2 and (WRIST[0]-.0075<=np.mean(P[[a,b],0])<=WRIST[1]+.0075)],int)
def boundary(p,F,e,z):
 a=angles(p,F,e);ok=np.isfinite(a)&np.isfinite(z);q=abs(a[ok]-z[ok]);return {'actualValidBoundaryEdges':int(ok.sum()),'actualNewUndefinedEdges':int((np.isfinite(z)&~np.isfinite(a)).sum()),'actualP95ChangeDeg':float(np.percentile(q,95))if len(q)else None,'actualMaxChangeDeg':float(q.max())if len(q)else None}
def seam_gap(p,groups):
 gg=[]
 for x in groups:
  q=p[x];gg.append(float(np.linalg.norm(q[:,None,:]-q[None,:,:],axis=2).max()*1000))
 return {'actualExactCoincidentGroups':len(gg),'actualMaxGapMM':max(gg,default=0.)}
def input_error(g,p,q,target):
 try:
  o=top_observe(mask(g,p,topcam()),q['actualKnownDigitSourceMetadata']);a=np.asarray(o['actualTopObservedXZ']);b=np.asarray(target['actualTopObservedXZ']);d=abs(a-b)*1000;v=np.r_[d[:5].ravel(),d[5:,1]]
  return {'actual14ScalarMAEMM':float(v.mean()),'actualMaxScalarMM':float(v.max()),'actualTipEuclideanMAEMM':float(np.linalg.norm(d[:5],axis=1).mean()),'actualPalmLateralMAEMM':float(d[5:,1].mean()),'actualReproducedSupport':o}
 except AssertionError as e:return {'actual14ScalarMAEMM':None,'actualMaxScalarMM':None,'failure':str(e)}
def selmask(h,sel):return (h>=0)&sel[np.maximum(h,0)]
def held(a,b,sel):
 v=selmask(a[0],sel);w=selmask(b[0],sel);i=v&w;u=v|w
 return {'actualSourceLocalWinnerPixels':int(v.sum()),'actualCandidateLocalWinnerPixels':int(w.sum()),'actualLocalMaskIoU':float(i.sum()/u.sum())if u.any()else None,'actualLocalCommonDepthMM':float(np.mean(abs(a[1][i]-b[1][i]))*1000)if i.any()else None}
def board(out,ims):
 n=236;im=Image.new('RGB',(4*(n+6)+12,70+3*(n+34)),'#edf2f7');d=ImageDraw.Draw(im);font=lambda a:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',a)
 d.text((6,7),'Actual native Hand_M pose | top-plane direct geometry',font=font(21),fill='#25374a')
 for i,a in enumerate(('T','N','A','B')):d.text((6+i*(n+6),42),{'T':'author target','N':'neutral donor','A':'global affine','B':'digit residual'}[a],font=font(14),fill='#25374a')
 for j,k in enumerate(('top','front','oblique')):
  y=70+j*(n+34);d.text((6,y),k,font=font(15),fill='#25374a')
  for i,a in enumerate(('T','N','A','B')):im.paste(Image.fromarray(ims[k,a]).resize((n,n),Image.Resampling.LANCZOS),(6+i*(n+6),y+20))
 p=out/'actual-hand-geometry-board.jpg';im.save(p,quality=91);return hf(p)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);start=time.monotonic();q=json.loads((D/'neutral-qualification.json').read_text());target=json.loads((D/'observations/acquisition.json').read_text());truth0=json.loads((D/'truth-private/actual-original-target-field-hash.json').read_text());fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text());se=json.loads((D/'neutral-seam-qualification.json').read_text())
 assert fr['protocolSHA']==hf(D/'protocol.md')and fr['actualSourceAcquisitionSHA']==hf(D/'observations/acquisition.json')==truth0['sourceAcquisitionSHA']and fr['nativeTargetShapeNeverRequestedByFit']
 raw0=raw();g=load(raw0,target=True);assert attrs(g)==q['actualOriginalNativeAttrs']==fr['actualOriginalSourceAttrs'];src=mesh_data(raw0)['SiroinoSotai_PC'];assert all(np.array_equal(g[k],src[v])for k,v in [('P','P'),('T','T'),('UV','TU'),('N','TN')]);td=g['truth']['Hand_M'];assert np.array_equal(td,src['shapes']['Hand_M'])and ah(td)==truth0['actualOriginalTargetDPSHA']
 P=g['P'];F=g['T'];T=P+td;loc=P[:,0]>WRIST[0];sel=loc[F].any(1);assert int(loc.sum())==998 and int(sel.sum())==1948
 vals={}
 for a,x in fr['arms'].items():
  p=fd/f'{a}-positions.npy';assert hf(p)==x['actualNativePositionFileSHA'];z=np.load(p);assert ah(z)==x['actualNativePositionArraySHA']and np.array_equal(z[~loc],P[~loc])and np.array_equal(z[:,1],P[:,1]);vals[a]=z
 pp=np.linalg.norm(td[:,[0,2]],axis=1)>.00005;aa=np.linalg.norm(td,axis=1)>.00005
 pa=loc&(pp|np.any(np.stack([np.linalg.norm((z-P)[:,[0,2]],axis=1)>.00005 for z in vals.values()]),axis=0));full=loc&(aa|np.any(np.stack([np.linalg.norm(z-P,axis=1)>.00005 for z in vals.values()]),axis=0))
 groups,meta,sk=memberships(g);pairs=se['actualSameOwnerExactCoincidentLocalGroups'];orig=outer={}
 inp=target['actualObservedSupport'];native={'actualOriginalTargetDPSHA':ah(td),'actualTrueLocalPlanarActiveV':int((loc&pp).sum()),'actualTrueLocalFullActiveV':int((loc&aa).sum()),'actualTrueLocalPlanarMaxMM':float(np.linalg.norm(td[loc][:,[0,2]],axis=1).max()*1000),'actualSelectedNativePlanarUnionV':int(pa.sum()),'actualSelectedNativeFullUnionV':int(full.sum()),'actualTrueLocalYMotionRMSMM':float(np.sqrt(np.mean(td[loc,1]**2))*1000),'actualTrueLocalYMotionMaxMM':float(abs(td[loc,1]).max()*1000),'actualOriginalGlobalOutsideActiveV':int((~loc&aa).sum()),'actualOriginalGlobalOutsideMaxMM':float(np.linalg.norm(td[~loc],axis=1).max()*1000),'actualSourceOriginalTrueSeamGap':seam_gap(T,pairs)}
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir()
 if native['actualTrueLocalPlanarActiveV']<30 or native['actualTrueLocalPlanarMaxMM']<.8:
  wr(out/'qualification-stop.json',{'native':native,'actualFreezeSHA':hf(fd/'freeze.json'),'scope':'Actual original native planar target challenge absent; no scoring or candidate rendering.'});print('source STOP');return
 tar={};neu={};st={};eligible=[]
 for y,p in HELD:
  C=heldcam(y,p);a=render(g,T,C);b=render(g,P,C);v=selmask(a[0],sel);w=selmask(b[0],sel);c=int((v^w).sum());k=f'{y},{p}';st[k]={'actualSourceNativeLocalChangedMaskPixels':c,'actualSourceHeldEligible':c>=50};tar[k]=a;neu[k]=b
  if c>=50:eligible.append(k)
 native['sourceHeldQualification']=st;native['actualSourceEligibleHeld']=eligible
 if len(eligible)<4:
  wr(out/'qualification-stop.json',{'native':native,'actualFreezeSHA':hf(fd/'freeze.json'),'scope':'Actual source held visibility challenge absent; no candidate scoring or render.'});print('source STOP');return
 native['actualSourceQualified']=True;es=boundary_edges(P,F);orig=angles(P,F,es);base=physical(T,F,sel);native['actualOriginalInheritedSelectedPhysical']={n:len(v)for n,v in base.items()};native['actualOriginalInheritedSelectedPhysicalIDs']={n:sorted(v)for n,v in base.items()};native['actualFixedSelectedNativeT']=int(sel.sum())
 n0=stat((P-T)[pa][:,[0,2]]);nf=stat((P-T)[full]);native['actualNeutralBaselinePlanar']=n0;native['actualNeutralBaselineFull']=nf
 res={};ims={};neutralViews={}
 for a,x in vals.items():
  pp0=stat((x-T)[pa][:,[0,2]]);f=stat((x-T)[full]);rr={'activeLocalPlanar':pp0,'activeLocalFull3D':f,'allBody3D':stat(x-T),'actualInputMeasurement':input_error(g,x,q,inp),'physical':rel(base,physical(x,F,sel)),'boundary':boundary(x,F,es,orig),'seam':seam_gap(x,pairs),'views':{},'perKnownDigitPlanar':{}}
  for k,w in groups.items():
   s=pa&(w>.5);rr['perKnownDigitPlanar'][k]=stat((x-T)[s][:,[0,2]])
  res[a]=rr
 for y,p in HELD:
  k=f'{y},{p}';C=heldcam(y,p);a=tar[k];b=neu[k];t=clay(T,F,a[0],C);n=clay(P,F,b[0],C);fn=dest/f'{y}-{p}-T.png';Image.fromarray(t).save(fn);st[k]['actualSourceClaySHA']=hf(fn);fn=dest/f'{y}-{p}-N.png';Image.fromarray(n).save(fn);neutralViews[k]=held(a,b,sel)|{'actualNeutralClaySHA':hf(fn)}
  tag='front'if(y,p)==(0,0)else 'oblique'if(y,p)==(35,35)else None
  if tag:ims[tag,'T']=t;ims[tag,'N']=n
  for j,x in vals.items():
   v=render(g,x,C);z=clay(x,F,v[0],C);f=dest/f'{y}-{p}-{j}.png';Image.fromarray(z).save(f);res[j]['views'][k]=held(a,v,sel)|{'actualCandidateClaySHA':hf(f)}
   if tag:ims[tag,j]=z
 C=topcam()
 for j,x in {'T':T,'N':P,**vals}.items():
  h,_=render(g,x,C);im=clay(x,F,h,C);p=dest/f'top-{j}.png';Image.fromarray(im).save(p);ims['top',j]=im
 for a,z in res.items():
  rows=[z['views'][k]for k in eligible];z['meanHeldLocalIoU']=float(np.mean([x['actualLocalMaskIoU']for x in rows]))if all(x['actualLocalMaskIoU']is not None for x in rows)else None;z['meanHeldLocalDepthMM']=float(np.mean([x['actualLocalCommonDepthMM']for x in rows]))if all(x['actualLocalCommonDepthMM']is not None for x in rows)else None
  t=z['activeLocalPlanar'];f=z['activeLocalFull3D'];b=z['boundary'];o=z['actualInputMeasurement'];g1=1-t['RMSMM']/n0['RMSMM']if n0['RMSMM']>1e-12 else None;z['actualPlanarGainVsNeutral']=g1
  gg={'sourceChallengeQualified':True,'actualNativePlanarAndFull3DGeometry':t['RMSMM']<=.75 and t['p95MM']<=1.5 and f['RMSMM']<=1.25 and f['p95MM']<=2.5,'actualPlanarGainVsNeutral20And01MM':g1 is not None and g1>=.2 and n0['RMSMM']-t['RMSMM']>=.1,'actualObservedTopSupport':o['actual14ScalarMAEMM']is not None and o['actual14ScalarMAEMM']<=.6 and o['actualMaxScalarMM']<=1.6,'actualHeldLocalShapeDepth':z['meanHeldLocalIoU']is not None and z['meanHeldLocalIoU']>=.97 and z['meanHeldLocalDepthMM']is not None and z['meanHeldLocalDepthMM']<=1.5,'actualZeroNovelSourceRelativeStrictDegenerate':all(x['new']==0 for x in z['physical'].values()),'actualNativeBoundarySeam':b['actualNewUndefinedEdges']==0 and b['actualMaxChangeDeg'] is not None and b['actualMaxChangeDeg']<=15 and z['seam']['actualMaxGapMM']<=.05,'originalNativeAttrsAndYOutsideExact':True}
  z['gates']=gg;z['absolutePass']=all(gg.values())
 A=res['A'];B=res['B'];av=A['activeLocalPlanar']['RMSMM'];bv=B['activeLocalPlanar']['RMSMM'];gain=1-bv/av if av>1e-12 else None;gg={'sourceQualified':True,'nativeActivePlanarGain15And01MM':gain is not None and gain>=.15 and av-bv>=.1,'nativeFull3DNoninferiority':B['activeLocalFull3D']['RMSMM']<=A['activeLocalFull3D']['RMSMM']+.1,'allKnownDigitPlanarNoninferior':all(B['perKnownDigitPlanar'][k]['RMSMM']is not None and A['perKnownDigitPlanar'][k]['RMSMM']is not None and B['perKnownDigitPlanar'][k]['RMSMM']<=A['perKnownDigitPlanar'][k]['RMSMM']+.15 for k in DIGITS),'observedTopSupportNoninferior':B['actualInputMeasurement']['actual14ScalarMAEMM']is not None and A['actualInputMeasurement']['actual14ScalarMAEMM']is not None and B['actualInputMeasurement']['actual14ScalarMAEMM']<=A['actualInputMeasurement']['actual14ScalarMAEMM']+.2,'heldLocalGeometryNoninferior':B['meanHeldLocalIoU']is not None and A['meanHeldLocalIoU']is not None and B['meanHeldLocalIoU']>=A['meanHeldLocalIoU']-.01 and B['meanHeldLocalDepthMM']is not None and A['meanHeldLocalDepthMM']is not None and B['meanHeldLocalDepthMM']<=A['meanHeldLocalDepthMM']+.1,'sourceRelativePhysicalNonincreaseZeroBDegenerate':B['physical']['strict']['new']<=A['physical']['strict']['new']and B['physical']['degenerate']['new']==0,'nativeBoundarySeamNoninferior':B['boundary']['actualP95ChangeDeg']<=A['boundary']['actualP95ChangeDeg']+2 and B['boundary']['actualMaxChangeDeg']<=A['boundary']['actualMaxChangeDeg']+5 and B['seam']['actualMaxGapMM']<=A['seam']['actualMaxGapMM']+.05,'absolutePassNoninferior':int(B['absolutePass'])>=int(A['absolutePass'])}
 out0={'actualFreezeSHA':hf(fd/'freeze.json'),'actualIndependentOriginalSourceGeometryAndTargetReadbackExact':True,'actualSourceOriginalArchiveUnchanged':hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36','actualNativeSource':native,'actualNeutralHeldViews':neutralViews,'arms':res,'relative':{'gates':gg,'pass':all(gg.values()),'planarGain':gain,'absolutePassCount':{j:int(v['absolutePass'])for j,v in res.items()}},'actualBoardSHA':board(out,ims),'elapsedS':time.monotonic()-start,'scope':'One actual same-source original Hand_M author target. Sparse true top planar tip/palm support only, four global and extra ten digit residual coefficients; fixed original Y/outside, original rig untouched, actual static local geometry, no whole hand/body, new identity, runtime/pose or art claim.'}
 wr(out/'result.json',out0);print('actual result',hf(out/'result.json'),out0['relative'],'neutral/A/B planar RMS',n0['RMSMM'],av,bv,flush=True)
if __name__=='__main__':main()
