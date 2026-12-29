"""Independent original actual source Foot_Slim evaluator, only after matched candidates freeze."""
from geometry_qa import *
from donor_probe import mesh_data
from PIL import ImageDraw,ImageFont
import subprocess,time
def fullrender(P,F,k):
 C=cam(k);h,_,d=raster(C(P),F,C.size,one_sided=False);return h,d
def boundary_edges(P,F,loc):
 e=collections.defaultdict(list)
 for i,t in enumerate(F):
  for a,b in zip(t,np.roll(t,1)):e[tuple(sorted((int(a),int(b))))].append(i)
 # Native original indexed two-face edges that touch local support, within fixed 7mm of either boundary plane.
 return np.asarray([j for (a,b),j in e.items()if len(j)==2 and (loc[a]or loc[b]) and min(abs(np.mean(P[[a,b],2])-z)for z in BOUND)<=.007],int)
def input_error(g,p,target):
 try:
  o=observes(*[isolated_mask(g,p,k)for k in TRAIN]);v=abs(np.asarray(o['actualSupportXYBoundsM'])-np.asarray(target['actualSupportXYBoundsM']))*1000
  return {'supportMAEMM':float(v.mean()),'supportMaxMM':float(v.max()),'perStationMeanMM':v.mean(1).tolist(),'actualReproducedBounds':o}
 except AssertionError as e:return {'supportMAEMM':None,'supportMaxMM':None,'reason':str(e)}
def board(out,ims):
 n=255;im=Image.new('RGB',(4*(n+6)+12,68+3*(n+32)),'#edf2f7');d=ImageDraw.Draw(im);font=lambda a:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',a)
 d.text((6,7),'Actual author Foot_Slim | fixed forefoot native geometry',font=font(22),fill='#25374a')
 for i,a in enumerate(('T','N','A','B')):d.text((6+i*(n+6),42),{'T':'author target','N':'neutral donor','A':'global affine','B':'local profile'}[a],font=font(15),fill='#25374a')
 for j,k in enumerate(('top','profile','oblique held')):
  y=68+j*(n+32);d.text((6,y),k,font=font(15),fill='#25374a')
  for i,a in enumerate(('T','N','A','B')):im.paste(Image.fromarray(ims[k,a]).resize((n,n),Image.Resampling.LANCZOS),(6+i*(n+6),y+20))
 p=out/'actual-forefoot-board.jpg';im.save(p,quality=92);return hf(p)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);start=time.monotonic();q=json.loads((D/'neutral-qualification.json').read_text());s=json.loads((D/'observations/acquisition.json').read_text());truth=json.loads((D/'truth-private/actual-author-field-hash.json').read_text());fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text())
 assert fr['protocolSHA']==hf(D/'protocol.md')and fr['actualSourceAcquisitionSHA']==hf(D/'observations/acquisition.json')==truth['sourceAcquisitionSHA']and fr['originalTargetFieldNeverRequestedByFit']
 a=raw();g=load(a,target=True);assert attrs(g)==q['actualOriginalNativeAttrs']==fr['actualOriginalNativeAttrs'];src=mesh_data(a)['SiroinoSotai_PC'];assert all(np.array_equal(g[k],src[z])for k,z in [('P','P'),('T','T'),('UV','TU'),('N','TN')])
 P=g['P'];F=g['T'];td=g['truth']['Foot_Slim'];assert np.array_equal(td,src['shapes']['Foot_Slim'])and ah(td)==truth['actualOriginalTargetDPSHA'];T=P+td
 foot,ob,loc,core=domains(g);sel=loc[F].any(1);cs=core[F].any(1)
 assert int(loc.sum())==166 and int(core.sum())==64 and int(sel.sum())==407 and int(cs.sum())==184
 vals={}
 for a,x in fr['arms'].items():
  p=fd/f'{a}-positions.npy';assert hf(p)==x['actualPositionFileSHA'];v=np.load(p);assert ah(v)==x['actualPositionArraySHA']and np.array_equal(v[~loc],P[~loc])and np.array_equal(v[:,2],P[:,2]);vals[a]=v
 act=np.linalg.norm(td[:,:2],axis=1)>.00005;full=np.linalg.norm(td,axis=1)>.00005
 act |= np.any(np.stack([np.linalg.norm((v-P)[:,:2],axis=1)>.00005 for v in vals.values()]),0)
 full |= np.any(np.stack([np.linalg.norm(v-P,axis=1)>.00005 for v in vals.values()]),0)
 ca=core&act;cf=core&full;la=loc&act;lf=loc&full
 native={'actualSourceTrueFieldSHA':ah(td),'actualTrueCoreXYActiveV':int((core&(np.linalg.norm(td[:,:2],axis=1)>.00005)).sum()),'actualTrueCoreXYMaxMM':float(np.linalg.norm(td[core,:2],axis=1).max()*1000),'actualTrueCoreZMotionRMSMM':float(np.sqrt(np.mean(td[core,2]**2))*1000),'actualTrueCoreZMotionMaxMM':float(abs(td[core,2]).max()*1000),'actualTrueOriginalOutsideActiveV':int(((~loc)&(np.linalg.norm(td,axis=1)>.00005)).sum()),'actualTrueOriginalOutsideMaxMM':float(np.linalg.norm(td[~loc],axis=1).max()*1000),'actualCoreActiveUnionXYV':int(ca.sum()),'actualCoreActiveUnionXYZV':int(cf.sum()),'actualLocalActiveUnionXYV':int(la.sum()),'actualLocalActiveUnionXYZV':int(lf.sum()),'actualTrueCoreSelectedNativeT':int(cs.sum()),'actualTrueLocalSelectedNativeT':int(sel.sum())}
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir()
 def stop(msg):
  wr(out/'qualification-stop.json',{'actualFreezeSHA':hf(fd/'freeze.json'),'sourceNative':native,'reason':msg});print('actual source STOP',msg,flush=True)
 if native['actualTrueCoreXYActiveV']<30 or native['actualTrueCoreXYMaxMM']<1.:stop('actual true source core planar challenge absent');return
 st={};tar={};neu={};eligible=[]
 for k in HELD:
  a=fullrender(T,F,k);b=fullrender(P,F,k);v=selmask(a[0],cs);w=selmask(b[0],cs);m=int((v^w).sum());j=','.join(map(str,k));st[j]={'actualSourceCoreChangedMaskPixels':m,'actualSourceHeldEligible':bool(m>=50 and v.sum()>=1000),'actualSourceCoreWinnerPixels':int(v.sum())};tar[j]=a;neu[j]=b
  if st[j]['actualSourceHeldEligible']:eligible.append(j)
 native['actualSourceHeldQualification']=st;native['actualSourceEligibleHeld']=eligible
 if len(eligible)<4:stop('fewer than four genuine source-held core visibility challenge views');return
 native['actualSourceQualified']=True
 # Compare unedited original source baseline to same actual underlying author geometry without hiding outside changes.
 ncu=stat((P-T)[ca,:2]);nfu=stat((P-T)[cf]);nlu=stat((P-T)[lf]);native.update({'actualNeutralCoreXY':ncu,'actualNeutralCoreXYZ':nfu,'actualNeutralLocalXYZ':nlu})
 es=boundary_edges(P,F,loc);assert len(es)>=10;old=angles(P,F,es);p0=physical(T,F,sel);native['actualOriginalInheritedSelectedPhysical']={k:len(v)for k,v in p0.items()};native['actualOriginalInheritedSelectedPhysicalIDs']={k:sorted(v)for k,v in p0.items()}
 r={};nv={};ims={};target=s['actualSourceObservedSupport'];bounds=[CORE[0],.04625,.0575,.06875,CORE[1]]
 for a,v in vals.items():
  x={'actualCoreXY':stat((v-T)[ca,:2]),'actualCoreXYZ':stat((v-T)[cf]),'actualLocalXY':stat((v-T)[la,:2]),'actualLocalXYZ':stat((v-T)[lf]),'actualAllBodyXYZ':stat(v-T),'actualSupportFit':input_error(g,v,target),'physical':rel(p0,physical(v,F,sel)),'boundary':boundary(v,F,es,old),'views':{},'actualCoreBandsXY':[]}
  for i,(l,h) in enumerate(zip(bounds,bounds[1:])):
   z=ca&(P[:,2]>=l)&((P[:,2]<=h)if i==3 else(P[:,2]<h));x['actualCoreBandsXY'].append(stat((v-T)[z,:2]))
  r[a]=x
 for k in HELD:
  j=','.join(map(str,k));a=tar[j];b=neu[j];C=cam(k);t=clay(T,F,a[0],C);n=clay(P,F,b[0],C);st[j]['sourceRGBSHA']=None
  for ar,im in [('T',t),('N',n)]:
   fn=dest/f'{k[0]}_{k[1]}_{ar}.png';Image.fromarray(im).save(fn)
   if ar=='T':st[j]['sourceRGBSHA']=hf(fn)
   else:nv[j]=held(a,b,cs)|{'neutralRGBSHA':hf(fn)}
   if k==(35,35):ims['oblique held',ar]=im
  for ar,v in vals.items():
   o=fullrender(v,F,k);im=clay(v,F,o[0],C);fn=dest/f'{k[0]}_{k[1]}_{ar}.png';Image.fromarray(im).save(fn);r[ar]['views'][j]=held(a,o,cs)|{'candidateRGBSHA':hf(fn)}
   if k==(35,35):ims['oblique held',ar]=im
 for k,tag in zip(TRAIN,('top','profile')):
  C=cam(k);tf=F[ob]
  for ar,v in {'T':T,'N':P,**vals}.items():
   h,_=isolated(g,v,k);im=clay(v,tf,h,C);fn=dest/f'{tag}_{ar}.png';Image.fromarray(im).save(fn);ims[tag,ar]=im
 def avg(q):
  h=[q[k]for k in eligible];return (float(np.mean([x['actualLocalMaskIoU']for x in h])) if all(x['actualLocalMaskIoU']is not None for x in h)else None,float(np.mean([x['actualLocalCommonDepthMM']for x in h]))if all(x['actualLocalCommonDepthMM']is not None for x in h)else None)
 for a,v in r.items():
  i,d=avg(v['views']);v['actualMeanHeldCoreIoU']=i;v['actualMeanHeldCoreDepthMM']=d
  axy=v['actualCoreXY'];axyz=v['actualCoreXYZ'];l=v['actualLocalXYZ'];su=v['actualSupportFit'];bd=v['boundary'];gain=1-axy['RMSMM']/ncu['RMSMM'];v['actualCoreXYGainVsNeutral']=gain
  gate={'sourceQualified':True,'actualNativeCoreAndLocalGeometry':axy['RMSMM']<=1.25 and axy['p95MM']<=2.5 and axyz['RMSMM']<=1.5 and axyz['p95MM']<=3 and l['RMSMM']<=2.0,'actualCoreGainVsNeutral20And015MM':gain>=.2 and ncu['RMSMM']-axy['RMSMM']>=.15,'actualTopProfileSupport':su['supportMAEMM'] is not None and su['supportMAEMM']<=.75 and su['supportMaxMM']<=2.,'actualHeldCoreGeometryDepth':i is not None and d is not None and i>=.97 and d<=1.5,'actualZeroNovelStrictDegenerate':all(q['new']==0 for q in v['physical'].values()),'actualBoundaryGeometricAngles':bd['actualNewUndefinedEdges']==0 and bd['actualMaxChangeDeg'] is not None and bd['actualMaxChangeDeg']<=15.,'actualOriginalFixedZOutsideAndAttrs':True};v['gates']=gate;v['absolutePass']=all(gate.values())
 A=r['A'];B=r['B'];av=A['actualCoreXY']['RMSMM'];bv=B['actualCoreXY']['RMSMM'];gain=1-bv/av;ab=A['boundary'];bb=B['boundary'];aview=A['actualMeanHeldCoreIoU'];bview=B['actualMeanHeldCoreIoU'];ad=A['actualMeanHeldCoreDepthMM'];bd=B['actualMeanHeldCoreDepthMM'];am= A['actualSupportFit']['supportMAEMM'];bm=B['actualSupportFit']['supportMAEMM']
 gates={'sourceQualified':True,'actualCoreXYGain15And01MM':gain>=.15 and av-bv>=.1,'actualCoreAndLocalXYZNoninferior':B['actualCoreXYZ']['RMSMM']<=A['actualCoreXYZ']['RMSMM']+.1 and B['actualLocalXYZ']['RMSMM']<=A['actualLocalXYZ']['RMSMM']+.1,'actualFourCoreBandsNoninferior':all(x['RMSMM']is not None and y['RMSMM']is not None and y['RMSMM']<=x['RMSMM']+.15 for x,y in zip(A['actualCoreBandsXY'],B['actualCoreBandsXY'])),'actualObservedSupportNoninferior':am is not None and bm is not None and bm<=am+.2,'actualHeldCoreNoninferior':all(x is not None for x in(aview,bview,ad,bd))and bview>=aview-.01 and bd<=ad+.1,'actualNativePhysicalNonincreaseZeroBDegenerate':B['physical']['strict']['new']<=A['physical']['strict']['new']and B['physical']['degenerate']['new']==0,'actualBoundaryNoninferior':bb['actualNewUndefinedEdges']<=ab['actualNewUndefinedEdges']and bb['actualP95ChangeDeg']<=ab['actualP95ChangeDeg']+2 and bb['actualMaxChangeDeg']<=ab['actualMaxChangeDeg']+5,'absolutePassNoninferior':int(B['absolutePass'])>=int(A['absolutePass'])}
 result={'actualFreezeSHA':hf(fd/'freeze.json'),'actualIndependentOriginalSourceGeometryAndTargetReadbackExact':True,'actualSourceOriginalArchiveUnchanged':hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36','actualSourceNative':native,'actualNeutralHeld':nv,'actualNeutralMeanHeldCoreIoU':avg(nv)[0],'actualNeutralMeanHeldCoreDepthMM':avg(nv)[1],'arms':r,'relative':{'gates':gates,'pass':all(gates.values()),'coreXYGain':gain,'absolutePassCount':{a:int(v['absolutePass'])for a,v in r.items()}},'actualBoardSHA':board(out,ims),'elapsedS':time.monotonic()-start,'scope':'One original genuine native Foot_Slim source; fixed static forefoot transverse XY and original Z/outside/rig/UV, source-assisted isolated true top/profile. No full feet/toes/role/rig/art/runtime claim.'}
 wr(out/'result.json',result);print('actual result',hf(out/'result.json'),result['relative'],'neutral/A/B core RMS',ncu['RMSMM'],av,bv,flush=True)
if __name__=='__main__':main()
