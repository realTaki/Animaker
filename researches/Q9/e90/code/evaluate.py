"""Only after A/B freeze: actual original target source, independent native readback, held geometry and strict contacts."""
from model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact
from PIL import ImageDraw,ImageFont
import subprocess,time
def stat(d):
 x=np.linalg.norm(d,axis=1)*1000;return {'V':len(x),'RMSMM':float(np.sqrt(np.mean(x*x)))if len(x)else None,'p95MM':float(np.percentile(x,95))if len(x)else None,'maxMM':float(x.max())if len(x)else None}
def physical(p,F,sel):
 q=p[F];a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);return {'strict':set(map(tuple,exact(p,F,sel).tolist())),'degenerate':set(map(int,np.flatnonzero((a<=1e-14)&sel)))}
def relation(t,p):return {k:{'source':len(v),'candidate':len(p[k]),'new':len(p[k]-v),'removed':len(v-p[k]),'newNativeIDs':sorted(p[k]-v)}for k,v in t.items()}
def diag(P,F):
 t=P[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);z=np.linalg.norm(n,axis=1);return np.divide(n,z[:,None],out=np.zeros_like(n),where=z[:,None]>1e-14),z
def dihedral(P,F,edges):
 n,z=diag(P,F);a,b=edges.T;good=(z[a]>1e-14)&(z[b]>1e-14);ang=np.full(len(a),np.nan);ang[good]=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',n[a[good]],n[b[good]]),-1,1)));return ang
def edges_near(P,F):
 edges=collections.defaultdict(list)
 for i,tr in enumerate(F):
  for j,k in zip(tr,np.roll(tr,1)):edges[tuple(sorted((int(j),int(k))))].append(i)
 zz=[]
 for (a,b),ids in edges.items():
  if len(ids)!=2:continue
  y=P[[a,b],1];mid=y.mean()
  # actual parent geometry edges near lower/upper exact profile boundaries, no global smoothing metric.
  if min(abs(mid-BOUND[0]),abs(mid-BOUND[1]))<=.0075:zz.append(ids)
 return np.asarray(zz,int)
def bound_turn(P,F,ids,base):
 v=dihedral(P,F,ids);ok=np.isfinite(v)&np.isfinite(base);x=np.abs(v[ok]-base[ok]);return {'actualValidEdgeCount':int(ok.sum()),'actualNewUndefinedEdges':int((np.isfinite(base)&~np.isfinite(v)).sum()),'actualP95AbsoluteDihedralChangeDeg':float(np.percentile(x,95))if len(x)else None,'actualMaxAbsoluteDihedralChangeDeg':float(x.max())if len(x)else None,'actualNewChangeGT10Count':int((x>10).sum())}
def input_error(g,P,obs):
 try:
  m=observe([render(g,P,y)[0]>=0 for y in TRAIN]);v=np.asarray(m['actualObservedBoundsByYaw']);q=np.asarray(obs['actualObservedBoundsByYaw']);e=abs(v-q)*1000
  return {'actualSupportBoundMAEMM':float(e.mean()),'actualSupportBoundMaxMM':float(e.max()),'actualReproducedObservedSupport':m}
 except AssertionError as e:return {'actualSupportBoundMAEMM':None,'actualSupportBoundMaxMM':None,'failure':str(e)}
def held_score(s,x,roi):
 a,b=s[0]>=0,x[0]>=0;u=(a|b)&roi;c=(a&b)&roi;return {'actualCoreMaskIoU':float(c.sum()/u.sum())if u.any()else None,'actualCoreCommonDepthMAEMM':float(np.mean(abs(s[1][c]-x[1][c]))*1000)if c.any()else None}
def board(out,ims,keys):
 n=210;im=Image.new('RGB',(8*(n+5)+12,72+len(keys)*(n+35)),'#eef2f7');d=ImageDraw.Draw(im);font=lambda a:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',a)
 d.text((6,7),'Actual native neck shape; fixed donor outside central neck',font=font(20),fill='#25374a')
 for i,y in enumerate((-35,65)):
  for j,a in enumerate(('T','N','A','B')):d.text((6+(i*4+j)*(n+5),40),f'{y:+d}° '+{'T':'author','N':'neutral','A':'axis','B':'radial'}[a],font=font(14),fill='#25374a')
 for k,key in enumerate(keys):
  yy=72+k*(n+35);d.text((6,yy),key,font=font(16),fill='#25374a')
  for i,y in enumerate((-35,65)):
   for j,a in enumerate(('T','N','A','B')):im.paste(Image.fromarray(ims[key,y,a]).resize((n,n),Image.Resampling.LANCZOS),(6+(i*4+j)*(n+5),yy+22))
 p=out/'actual-held-neck-board.jpg';im.save(p,quality=91);return hf(p)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);start=time.monotonic();q=json.loads((D/'neutral-qualification.json').read_text());a0=json.loads((D/'observations/acquisition.json').read_text());t0=json.loads((D/'truth-private/actual-original-target-field-hashes.json').read_text());fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text())
 assert fr['protocolSHA']==hf(D/'protocol.md') and fr['actualObservationAcquisitionSHA']==hf(D/'observations/acquisition.json')==t0['actualSourceAcquisitionSHA'] and fr['targetNativeShapeValuesNeverRequestedByFit']
 a=raw();g=load(a,target=True);assert attrs(g)==q['actualSourceNeutralAttrs']==fr['actualOriginalSourceAttrs'];src=mesh_data(a)['SiroinoSotai_PC'];assert all(np.array_equal(g[k],src[v])for k,v in [('P','P'),('T','T'),('UV','TU'),('N','TN')]);assert all(np.array_equal(g['truth'][k],src['shapes'][k])for k in KEYS)
 P=g['P'];F=g['T'];local=(P[:,1]>BOUND[0])&(P[:,1]<BOUND[1]);core=(P[:,1]>=CORE[0])&(P[:,1]<=CORE[1]);selected=local[F].any(1);assert local.sum()==76 and core.sum()==54
 e=edges_near(P,F);orig=dihedral(P,F,e);assert len(e)>0
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();rows={};ims={};elig=[];sourcequal={}
 c=cam(0);v=c(np.array([[0.,CORE[0],CENTER[2]],[0.,CORE[1],CENTER[2]]]))[:,1];rr=np.arange(N)+.5;roi=np.broadcast_to((rr[:,None]>=v.min())&(rr[:,None]<=v.max()),(N,N))
 for k in fr['actualQualifiedTargets']:
  td=g['truth'][k];assert ah(td)==t0['actualOriginalAuthorKeys'][k]['actualOriginalNativeTargetDPSHA'];true=P+td;aa=np.linalg.norm(td,axis=1)>.00005
  zz={j:np.load(fd/f'{k}-{j}-positions.npy')for j in ('A','B')}
  for j,x in zz.items():r=fr['cases'][k]['arms'][j];assert hf(fd/f'{k}-{j}-positions.npy')==r['actualFileSHA']and ah(x)==r['actualNativePositionSHA']and np.array_equal(x[~local],P[~local])and np.array_equal(x[:,1],P[:,1])
  act=core&(aa|np.any(np.stack([np.linalg.norm(x-P,axis=1)>.00005 for x in zz.values()]),axis=0))
  rr={'actualOriginalTargetDPSHA':ah(td),'actualSourceTrueCoreActiveV':int((core&aa).sum()),'actualTargetTruthCoreMaxMM':float(np.linalg.norm(td[core],axis=1).max()*1000),'actualSourceCoreActiveUnionV':int(act.sum()),'actualTruthCoreYMotionRMSMM':float(np.sqrt(np.mean(td[core,1]**2))*1000),'actualTruthCoreYMotionMaxMM':float(np.max(abs(td[core,1]))*1000),'actualOriginalUnmodeledOutsideActiveV':int((aa&~local).sum()),'actualOriginalUnmodeledOutsideMaxMM':float(np.linalg.norm(td[~local],axis=1).max()*1000),'sourceViews':{}}
  geoq=bool(rr['actualSourceTrueCoreActiveV']>=10 and rr['actualTargetTruthCoreMaxMM']>=.5);rr['actualSourceNativeCoreChallengeQualified']=geoq
  values={};neut={}
  for y in HELD:
   h,d=render(g,true,y);hn,dn=render(g,P,y);v=int((((h>=0)^(hn>=0))&roi).sum());rr['sourceViews'][str(y)]={'actualSourceCoreChangedMaskPixels':v,'actualSourceHeldEligible':v>=50}
   values[y]=(h,d);neut[y]=(hn,dn)
  ys=[y for y in HELD if rr['sourceViews'][str(y)]['actualSourceHeldEligible']]
  rr['actualEligibleHeldYaws']=ys;rr['actualSourceQualified']=geoq and len(ys)>=4;sourcequal[k]=rr
  if not rr['actualSourceQualified']:print(k,'source target held abstain; no scores',rr,flush=True);continue
  elig.append(k);base=physical(true,F,selected);rr['actualSourceInheritedPhysical']={j:len(x)for j,x in base.items()};rr['actualSourceInheritedPhysicalIDs']={j:sorted(x)for j,x in base.items()};rr['actualSelectedPhysicalT']=int(selected.sum());rr['actualBoundaryEdgeCount']=len(e)
  n0=stat((P-true)[act]);rr['neutralCoreActive']=n0
  r={j:{'actualCoreActive':stat((x-true)[act]),'allLocalNative':stat((x-true)[local]),'allBodyNative':stat(x-true),'actualReproducedInput':input_error(g,x,a0['actualSourceCases'][k]['actualObservedSupport']),'actualSourceRelativePhysical':relation(base,physical(x,F,selected)),'actualBoundaryTurn':bound_turn(x,F,e,orig),'views':{}}for j,x in zz.items()}
  rr['neutralViews']={}
  for y in HELD:
   cc=cam(y);T=values[y];N0=neut[y];tv=clay(true,F,T[0],cc);nv=clay(P,F,N0[0],cc);fn=dest/f'{k}-{y}-source.png';Image.fromarray(tv).save(fn);rr['sourceViews'][str(y)]['actualSourceClayPNGSHA']=hf(fn);fn=dest/f'{k}-{y}-neutral.png';Image.fromarray(nv).save(fn);rr['neutralViews'][str(y)]=held_score(T,N0,roi)|{'actualNeutralClayPNGSHA':hf(fn)}
   if y in (-35,65):ims[k,y,'T']=tv;ims[k,y,'N']=nv
   for j,x in zz.items():
    vv=render(g,x,y);im=clay(x,F,vv[0],cc);fn=dest/f'{k}-{y}-{j}.png';Image.fromarray(im).save(fn);r[j]['views'][str(y)]=held_score(T,vv,roi)|{'actualCandidateClayPNGSHA':hf(fn)}
    if y in (-35,65):ims[k,y,j]=im
  for j,z in r.items():
   rows0=[z['views'][str(y)]for y in ys];z['actualMeanHeldIoU']=float(np.mean([v['actualCoreMaskIoU']for v in rows0])) if all(v['actualCoreMaskIoU']is not None for v in rows0)else None
   z['actualMeanHeldDepthMM']=float(np.mean([v['actualCoreCommonDepthMAEMM']for v in rows0])) if all(v['actualCoreCommonDepthMAEMM']is not None for v in rows0)else None
   u=z['actualCoreActive'];ni=n0['RMSMM'];err=u['RMSMM'];gain=1-err/ni if ni and ni>1e-12 else None;z['actualCoreGainVsNeutral']=gain
   b0=z['actualBoundaryTurn'];inp=z['actualReproducedInput'];gs={'sourceChallengeQualified':True,'actualCoreGeometryRMSP95':err<=1 and u['p95MM']<=2,'actualGainOverNeutral20PercentAnd015MM':gain is not None and gain>=.2 and ni-err>=.15,'actualSparseSupportReproduction':inp['actualSupportBoundMAEMM']is not None and inp['actualSupportBoundMAEMM']<=.75 and inp['actualSupportBoundMaxMM']<=2,'actualHeldCoreShapeDepth':z['actualMeanHeldIoU']is not None and z['actualMeanHeldIoU']>=.97 and z['actualMeanHeldDepthMM']is not None and z['actualMeanHeldDepthMM']<=1,'actualNoNewSourceRelativeStrictOrDegenerate':all(v['new']==0 for v in z['actualSourceRelativePhysical'].values()),'actualNativeBoundaryTurns':b0['actualNewUndefinedEdges']==0 and b0['actualMaxAbsoluteDihedralChangeDeg']is not None and b0['actualMaxAbsoluteDihedralChangeDeg']<=15,'originalYAndOutsideAndNativeAttrsExact':True}
   z['gates']=gs;z['absolutePass']=all(gs.values())
  rr.update(r);rows[k]=rr;print(k,'neutral/A/B core RMS',ni,*[r[j]['actualCoreActive']['RMSMM']for j in ('A','B')],'absolute',[r[j]['absolutePass']for j in ('A','B')],flush=True)
 if not rows:
  wr(out/'qualification-stop.json',{'actualFreezeSHA':hf(fd/'freeze.json'),'sourceCases':sourcequal,'scope':'Original held source actual native core or raster challenge not qualified. No scoring or candidate rendering.'});print('actual source STOP');return
 avg={a:float(np.mean([r[a]['actualCoreActive']['RMSMM']for r in rows.values()]))for a in ('A','B')};gain=1-avg['B']/avg['A'] if avg['A']>1e-12 else None;counts={a:sum(int(r[a]['absolutePass'])for r in rows.values())for a in ('A','B')}
 gg={'allObservedCasesActualNativeCoreAndHeldQualified':len(rows)==len(fr['actualQualifiedTargets']),'meanNativeCoreGain15PercentAnd01MM':gain is not None and gain>=.15 and avg['A']-avg['B']>=.1,'perCaseCoreNoninferiority':all(r['B']['actualCoreActive']['RMSMM']<=r['A']['actualCoreActive']['RMSMM']+.1 for r in rows.values()),'actualObservedSupportNoninferior':all(r['B']['actualReproducedInput']['actualSupportBoundMAEMM']is not None and r['A']['actualReproducedInput']['actualSupportBoundMAEMM']is not None and r['B']['actualReproducedInput']['actualSupportBoundMAEMM']<=r['A']['actualReproducedInput']['actualSupportBoundMAEMM']+.2 for r in rows.values()),'heldCoreGeometryNoninferior':all(r['B']['actualMeanHeldIoU']is not None and r['A']['actualMeanHeldIoU']is not None and r['B']['actualMeanHeldIoU']>=r['A']['actualMeanHeldIoU']-.01 and r['B']['actualMeanHeldDepthMM']is not None and r['A']['actualMeanHeldDepthMM']is not None and r['B']['actualMeanHeldDepthMM']<=r['A']['actualMeanHeldDepthMM']+.1 for r in rows.values()),'sourceRelativeContactNonincreaseNoBDegenerate':sum(r['B']['actualSourceRelativePhysical']['strict']['new']for r in rows.values())<=sum(r['A']['actualSourceRelativePhysical']['strict']['new']for r in rows.values())and all(r['B']['actualSourceRelativePhysical']['degenerate']['new']==0 for r in rows.values()),'nativeBoundaryTurnNoninferior':all(r['B']['actualBoundaryTurn']['actualP95AbsoluteDihedralChangeDeg']<=r['A']['actualBoundaryTurn']['actualP95AbsoluteDihedralChangeDeg']+2 and r['B']['actualBoundaryTurn']['actualMaxAbsoluteDihedralChangeDeg']<=r['A']['actualBoundaryTurn']['actualMaxAbsoluteDihedralChangeDeg']+5 for r in rows.values()),'absolutePassCountNoninferior':counts['B']>=counts['A']}
 z={'actualFreezeSHA':hf(fd/'freeze.json'),'actualIndependentOriginalNativeTargetAndNeutralReadbackExact':True,'actualNativeSourceOriginalArchiveUnchanged':hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36','actualSourceQualificationAfterFreeze':sourcequal,'cases':rows,'relative':{'meanActiveCoreRMSMM':avg,'gain':gain,'gates':gg,'pass':all(gg.values()),'absolutePassCount':counts},'actualBoardSHA':board(out,ims,list(rows)),'elapsedS':time.monotonic()-start,'scope':'Actual original native central neck only, fixed original donor Y and outside profile boundary, same two calibrated source silhouettes and four station rows, target true P isolated. No new full head/neck adapter/body/rig or visible art claim.'}
 wr(out/'result.json',z);print('actual result',hf(out/'result.json'),z['relative'])
if __name__=='__main__':main()
