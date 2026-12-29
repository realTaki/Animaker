"""Actual original target M evaluator after both candidate sidecar sets freeze."""
from model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import subprocess,time
def stat(d):
 z=np.linalg.norm(d,axis=1)*1000;return {'V':len(z),'RMSMM':float(np.sqrt(np.mean(z*z)))if len(z)else None,'p95MM':float(np.percentile(z,95))if len(z)else None,'maxMM':float(z.max())if len(z)else None}
def phys(P,F,s):
 z=P[F];area=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'strict':set(map(tuple,exact(P,F,s).tolist())),'degenerate':set(map(int,np.flatnonzero((area<=1e-14)&s)))}
def board(out,ims,rows,kind):
 n=235;rh=235;im=Image.new('RGB',(6*(n+7)+16,74+len(rows)*(rh+44)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual native original author medium size / '+kind,font=font(21),fill='#263849')
 for j,ang in enumerate(((-35,0),(35,0))):
  for i,a in enumerate(('T','A','B')):d.text((9+(j*3+i)*(n+7),43),f'{ang[0]:+d}° '+{'T':'author M','A':'linear','B':'PCHIP'}[a],font=font(15),fill='#263849')
 for j,(k,r)in enumerate(rows.items()):
  y=74+j*(rh+44);d.text((9,y),f"{k} | active RMS mm A/B {r['A']['activeUnion']['RMSMM']:.3f}/{r['B']['activeUnion']['RMSMM']:.3f}",font=font(15),fill='#263849')
  for i,angle in enumerate(((-35,0),(35,0))):
   for p,a in enumerate(('T','A','B')):
    z=ims[k,angle,a];im.paste(Image.fromarray(z[0]if kind=='clay'else np.repeat((z[1].astype(np.uint8)*255)[:,:,None],3,axis=2)).resize((n,n),Image.Resampling.LANCZOS),(9+(i*3+p)*(n+7),y+23))
 fn=out/f'actual-{kind}-board.jpg';im.save(fn,quality=91);return hf(fn)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);fd=D/'frozen'
 if not (fd/'freeze.json').exists():raise SystemExit('No matched source observation qualified freeze')
 start=time.monotonic();fr=json.loads((fd/'freeze.json').read_text());assert fr['actualTargetMFieldNeverRequestedByFit']and fr['protocolSHA']==hf(D/'protocol.md');A=raw();g=load(A,target=True);q=json.loads((D/'source-qualification.json').read_text());assert attrs(g)==q['actualOriginalNativeAttrs']==fr['actualSourceOriginalNativeAttrs'];full=mesh_data(A)['SiroinoSotai_PC'];assert all(np.array_equal(g[k],full[v])for k,v in [('P','P'),('T','T'),('UV','TU'),('N','TN')])
 tr=json.loads((D/'truth-private'/'source-acquisition-private.json').read_text());P=g['P'];F=g['T'];out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();rows={};ims={}
 for k,rec in fr['cases'].items():
  fam=FAMILIES[k];td=g['truth'][fam['target']];assert ah(td)==tr['authorSourceTrueFields'][k]['actualOriginalAuthorTargetDPSHA']and np.array_equal(td,full['shapes'][fam['target']])
  dz={}
  for a,z in rec['arms'].items():
   fn=fd/f'{k}-{a}-delta.npy';assert hf(fn)==z['actualNativeDPFileSHA'];d=np.load(fn);assert ah(d)==z['actualNativeDPArraySHA'];dz[a]=d
  s=g['known'][k+'_Slim'];b=g['known'][k+'_L'];sup=np.any(np.stack([s,b])!=0,axis=(0,2));assert ah(sup)==rec['sameSourceKnownSupportSHA'];assert all(not d[~sup].any()for d in dz.values())
  tv=np.linalg.norm(td,axis=1)>.00005;union=tv|np.any(np.stack([np.linalg.norm(d,axis=1)>.00005 for d in dz.values()]),axis=0);sel=union[F].any(1)
  qual=bool(tv.sum()>=20 and np.max(np.linalg.norm(td,axis=1))>.0002 and all(not np.array_equal(td,z)for z in (s,b,np.zeros_like(td))))
  rr={'actualTrueNativeMTargetDPSHA':ah(td),'actualSourceTrueTargetActiveV':int(tv.sum()),'actualSourceTrueTargetUnsupportedActiveV':int((tv&~sup).sum()),'actualSourceCandidateActiveUnionV':int(union.sum()),'actualSourceTrueGeometryQualified':qual,'actualSelectedNativePhysicalT':int(sel.sum()),'actualInheritedSourcePhysical':{},'actualInheritedSourcePairIDs':{},'sourceViews':{}}
  for a,d in dz.items():rr[a]={'activeUnion':stat((d-td)[union]),'allNativeV':stat(d-td),'trueKnownSupportActive':stat((d-td)[union&sup]),'trueUnsupportedActive':stat((d-td)[union&~sup]),'physical':{},'views':{}}
  p=fr['actualMeasurementQualification'][k]['actualTargetObservedScalarMM']
  for a,d in dz.items():
   try:
    m=measure(k,[mask(g,P+d,k,x)for x in train_angles(k)]);rr[a]['actualReproducedObservedScalarMM']=m['scalarMeanMM'];rr[a]['actualSourceScalarResidualMM']=abs(m['scalarMeanMM']-p)
   except AssertionError:rr[a]['actualReproducedObservedScalarMM']=None;rr[a]['actualSourceScalarResidualMM']=None
  for w in (.5,1.):
   base=phys(P+td*w,F,sel);rr['actualInheritedSourcePhysical'][str(w)]={k:len(v)for k,v in base.items()};rr['actualInheritedSourcePairIDs'][str(w)]={k:sorted(v)for k,v in base.items()}
   for a,d in dz.items():
    z=phys(P+d*w,F,sel);rr[a]['physical'][str(w)]={k:{'source':len(base[k]),'candidate':len(v),'new':len(v-base[k]),'missing':len(base[k]-v),'newNativeIDs':sorted(v-base[k])}for k,v in z.items()}
  eligible=[];vv={}
  for angle in HELD:
   n=mask(g,P,k,angle);T=source_native_read(g,P+td,k,angle);src=T[1];key=str(angle);sourceok=int((src^n).sum())>=20
   if sourceok:eligible.append(key)
   fn=dest/f'{k}-{angle[0]:+d}-{angle[1]:+d}-source.png';Image.fromarray(T[0]).save(fn);ims[k,angle,'T']=(T[0],T[1]);rr['sourceViews'][key]={'actualSourceClayPNG':hf(fn),'actualSourceChangedMaskPixels':int((src^n).sum()),'actualSourceViewQualified':sourceok}
   for a,d in dz.items():
    Q=source_native_read(g,P+d,k,angle);mask0=Q[1];co=src&mask0;fn=dest/f'{k}-{angle[0]:+d}-{angle[1]:+d}-{a}.png';Image.fromarray(Q[0]).save(fn);ims[k,angle,a]=(Q[0],Q[1]);rr[a]['views'][key]={'actualCandidateClayPNG':hf(fn),'actualHeldMaskIoU':float(co.sum()/max(1,(src|mask0).sum())),'actualCommonDepthMM':float(abs(T[2][co]-Q[2][co]).mean()*1000)if co.any()else None}
  rr['actualEligibleHeldViews']=eligible;rr['actualSourceQualified']=bool(qual and len(eligible)>=3)
  for a,d in dz.items():
   r=rr[a];v=[r['views'][k]for k in eligible];r['actualMeanEligibleHeldMaskIoU']=float(np.mean([z['actualHeldMaskIoU']for z in v]))if v else None;r['actualMeanEligibleHeldDepthMAEMM']=float(np.mean([z['actualCommonDepthMM']for z in v]))if v and all(z['actualCommonDepthMM']is not None for z in v)else None;r['actualNovelOccurrences']={k:sum(z[k]['new']for z in r['physical'].values())for k in ('strict','degenerate')}
   a0=r['activeUnion'];gs={'sourceQualified':rr['actualSourceQualified'],'actualNativeActiveGeometry':bool(a0['RMSMM']<=1 and a0['p95MM']<=2),'actualObservedScalar':bool(r['actualSourceScalarResidualMM']is not None and r['actualSourceScalarResidualMM']<=.5),'actualHeldShapeDepth':bool(v and r['actualMeanEligibleHeldMaskIoU']>=.96 and r['actualMeanEligibleHeldDepthMAEMM']is not None and r['actualMeanEligibleHeldDepthMAEMM']<=1),'actualNoNewPhysical':all(z==0 for z in r['actualNovelOccurrences'].values()),'originalNativeAttrsAndSidecarExact':True};r['gates']=gs;r['absolutePass']=all(gs.values())
  rows[k]=rr;print(k,'p',p,'true active',rr['actualSourceTrueTargetActiveV'],'unsupported',rr['actualSourceTrueTargetUnsupportedActiveV'],'qual',rr['actualSourceQualified'],[(a,rr[a]['activeUnion']['RMSMM'],rr[a]['actualSourceScalarResidualMM'],rr[a]['actualNovelOccurrences'],rr[a]['absolutePass'])for a in ('A','B')],flush=True)
 elig=[r for r in rows.values()if r['actualSourceQualified']];avg={a:float(np.mean([r[a]['activeUnion']['RMSMM']for r in elig])) if elig else None for a in ('A','B')};gain=1-avg['B']/avg['A']if avg['A'] is not None and avg['A']>1e-12 else None
 rel={'atLeast2ActualSourceQualified':len(elig)>=2,'actualActiveRMSGain20And01MM':bool(gain is not None and gain>=.2 and avg['A']-avg['B']>=.1),'perCaseActiveNativeNoninferior':bool(elig and all(r['B']['activeUnion']['RMSMM']<=r['A']['activeUnion']['RMSMM']+.1 for r in elig)),'actualNovelStrictNonincreaseAndNoBNewDeg':sum(r['B']['actualNovelOccurrences']['strict']for r in rows.values())<=sum(r['A']['actualNovelOccurrences']['strict']for r in rows.values())and all(r['B']['actualNovelOccurrences']['degenerate']==0 for r in rows.values()),'actualInputScalarNoninferior':bool(elig and all(r['A']['actualSourceScalarResidualMM']is not None and r['B']['actualSourceScalarResidualMM']is not None and r['B']['actualSourceScalarResidualMM']<=r['A']['actualSourceScalarResidualMM']+.1 for r in elig)),'actualHeldShapeDepthNoninferior':bool(elig and all(r['A']['actualMeanEligibleHeldDepthMAEMM']is not None and r['B']['actualMeanEligibleHeldDepthMAEMM']is not None for r in elig)and np.mean([r['B']['actualMeanEligibleHeldMaskIoU']-r['A']['actualMeanEligibleHeldMaskIoU']for r in elig])>=-.01 and np.mean([r['B']['actualMeanEligibleHeldDepthMAEMM']-r['A']['actualMeanEligibleHeldDepthMAEMM']for r in elig])<=.1),'absolutePassNoninferior':sum(r['B']['absolutePass']for r in rows.values())>=sum(r['A']['absolutePass']for r in rows.values())}
 boards={kind:board(out,ims,rows,kind)for kind in ('clay','mask')};res={'actualFreezeSHA':hf(fd/'freeze.json'),'actualSourceIndependentNativeDecoderExact':True,'actualMeasuredBracketQualification':fr['actualMeasurementQualification'],'cases':rows,'relative':{'gates':rel,'pass':all(rel.values()),'actualQualifiedFamilies':len(elig),'meanActiveNativeRMSMM':avg,'gain':gain,'absolutePassCount':{a:sum(r[a]['absolutePass']for r in rows.values())for a in ('A','B')}},'actualBoardsSHA':boards,'elapsedS':time.monotonic()-start,'scope':'Actual native source author regional size field interpolation from actual calibrated source masks; same donor true M key, no unseen identity/body general inference, source neutral rig and native source untouched; local actual native clay/silhouette/depth, no source texture or runtime claim.'}
 wr(out/'result.json',res);print('actual result',hf(out/'result.json'),res['relative'])
if __name__=='__main__':main()
