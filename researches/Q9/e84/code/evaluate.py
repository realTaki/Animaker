"""Evaluate original native known-source bilateral keys after both candidate fields frozen."""
from model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import Image,ImageDraw,ImageFont
import subprocess,time
def stat(x):
 v=np.linalg.norm(x,axis=1)*1000;return {'V':len(v),'RMSMM':float(np.sqrt(np.mean(v*v)))if len(v)else None,'p95MM':float(np.percentile(v,95))if len(v)else None,'maxMM':float(v.max())if len(v)else None}
def phys(body,clothes,bt,ct,sel):
 t=clothes[ct];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
 return {'self':set(map(tuple,exact(clothes,ct,sel).tolist())),'body':set(map(tuple,cross_exact(clothes,ct,body,bt,selected_a=sel).tolist())),'degenerate':set(map(int,np.flatnonzero((a<=1e-14)&sel)))}
def delta(base,cand):return {k:{'source':len(v),'candidate':len(cand[k]),'new':len(cand[k]-v),'removed':len(v-cand[k]),'newNativeIDs':sorted(cand[k]-v),'removedNativeIDs':sorted(v-cand[k])}for k,v in base.items()}
def score(a,b,ids):
 im,h,dep=a;v,j,dd=b;s=np.isin(h,ids);t=np.isin(j,ids);ix=s&t;u=s|t;fg=h>=0;f=j>=0
 return {'actualSourceIncidentVisiblePixels':int(s.sum()),'actualCandidateIncidentVisiblePixels':int(t.sum()),'actualOverlapIncidentIoU':float(ix.sum()/u.sum())if u.any()else None,'actualCommonIncidentDepthMAEMM':float(np.mean(abs(dep[ix]-dd[ix]))*1000)if ix.any()else None,'actualFullCropForegroundIoU':float((fg&f).sum()/max(1,(fg|f).sum())),'actualFullCropRGBMAE':float(abs(im.astype(np.int16)-v.astype(np.int16)).mean()),'actualVisibleWinnerIDMismatchPixels':int((h!=j).sum())}
def board(out,ims,mode):
 # Fixed real source/-65 and +35 two angles; no hidden target-driven yaw choice.
 n=218;rh=218;board=Image.new('RGB',(6*(n+6)+12,70+len(TARGETS)*(rh+40)),'#edf2f7');d=ImageDraw.Draw(board);font=lambda a:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',a)
 d.text((7,8),'Actual original bilateral OFF | '+mode+' clay',font=font(22),fill='#253a4d')
 for i,y in enumerate((-65,35)):
  for j,a in enumerate(('T','A','B')):d.text((7+(3*i+j)*(n+6),42),f'{y:+d}° '+{'T':'source','A':'sum','B':'equal once'}[a],font=font(15),fill='#253a4d')
 for k,key in enumerate(TARGETS):
  yy=70+k*(rh+40);d.text((7,yy),key,font=font(16),fill='#253a4d')
  for i,y in enumerate((-65,35)):
   for j,a in enumerate(('T','A','B')):board.paste(Image.fromarray(ims[key,mode,y,a]).resize((n,n),Image.Resampling.LANCZOS),(7+(3*i+j)*(n+6),yy+23))
 p=out/f'actual-{mode}-board.jpg';board.save(p,quality=91);return hf(p)
def main():
 subprocess.run(['sha256sum','-c','protocol.sha256'],cwd=D,check=True);start=time.monotonic();fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text());q0=json.loads((D/'source-qualification.json').read_text())
 assert fr['protocolSHA']==hf(D/'protocol.md')and fr['sourceQualificationSHA']==hf(D/'source-qualification.json')and fr['targetBilateralFieldsNeverExtracted']
 a=raw();g=load(a,target=True);assert attrs(g)==fr['sourceActualAttrs']==q0['actualOriginalSourceAttrs'];native=mesh_data(a)
 assert all(np.array_equal(g[k][v],native[k][v2])for k in g for v,v2 in [('P','P'),('T','T'),('UV','TU'),('N','TN')])
 assert all(np.array_equal(g[k]['truth'][t],native[k]['shapes'][t])for k in g for t in TARGETS)
 c=g['clothes'];b=g['Body'];roles={};out=D/'evaluated';out.mkdir(exist_ok=False)
 # Original isolated target eligibility first, *before* candidate scoring or held rendering.
 for k in TARGETS:
  f=fr['cases'][k];l,r=c['known'][k+'_L'],c['known'][k+'_R'];eq=known_overlap(l,r);ov=eq&(np.linalg.norm(l,axis=1)>.00005)
  assert ah(np.flatnonzero(ov))==f['significantSharedRowSHA'];truth=c['truth'][k];body=b['truth'][k]
  ta=np.linalg.norm(truth,axis=1)>.00005;trueov=ta&ov;v=np.linalg.norm(truth[ov],axis=1)*1000
  assert all(np.isfinite(z).all()for z in (truth,body))
  roles[k]={'actualOriginalClothesTruthDPSHA':ah(truth),'actualOriginalBodyTruthDPSHA':ah(body),'actualTrueClothesActiveV':int(ta.sum()),'actualTrueSharedActiveV':int(trueov.sum()),'actualTrueSharedMaxMM':float(v.max()),'actualTrueSharedMinMM':float(v.min()),'actualSourceNativeChallengeQualified':bool(ta.sum()>=2 and trueov.sum()==2 and v.max()>=1.)}
 if not all(x['actualSourceNativeChallengeQualified']for x in roles.values()):
  wr(out/'qualification-stop.json',{'cases':roles,'actualFreezeSHA':hf(fd/'freeze.json'),'STOP':'At least one source original bilateral native challenge absent; no scoring, no held/candidate rendering, no substitute.'});print('actual source STOP',hf(out/'qualification-stop.json'));return
 # Actual source-only no candidate score yet. Check native owner isolated source visibility after target reveal.
 cc=components(c['P'],c['F']);fullP=np.vstack((b['P'],c['P']));fullcam={'center':((fullP.min(0)+fullP.max(0))/2).tolist(),'span':float(np.ptp(fullP,axis=0).max()*1.2)}
 inspections={};source_reads={}
 for k in TARGETS:
  f=fr['cases'][k];l,r=c['known'][k+'_L'],c['known'][k+'_R'];eq=known_overlap(l,r);ov=eq&(np.linalg.norm(l,axis=1)>.00005);ff=ov[c['T']].any(1);ids=np.flatnonzero(ff)+len(b['T']);own=next(x for x in cc if set(np.flatnonzero(ov))&set(x['rawVIndices']));iso=np.all(np.isin(c['T'],own['rawVIndices']),axis=1);t=q0['targets'][k]
  assert ah(np.flatnonzero(iso))==t['actualOriginalOwnerRawFaceTriangleIDSHA']and ah(np.flatnonzero(ff))==t['actualSourceIncidentNativeFaceIDSHA']
  cam=t['actualSourceNeutralLocalCamera'];p=c['P']+c['truth'][k];bp=b['P']+b['truth'][k]
  v=[]
  for y in HELD:
   z=scene_render(g,bp,p,y,cam['center'],cam['span'],iso);source_reads[k,y]=z;v.append({'yaw':y,'actualIsolatedNativeOverlapIncidentPixels':visible(z[1],ids)})
  e=[z['yaw']for z in v if z['actualIsolatedNativeOverlapIncidentPixels']>=25]
  inspections[k]=(eq,ov,ids,iso,cam,e);roles[k]['actualSourceIsolatedHeldSupport']=v;roles[k]['actualIsolatedVisibilityQualified']=len(e)>=2
 if not all(x['actualIsolatedVisibilityQualified']for x in roles.values()):
  wr(out/'qualification-stop.json',{'cases':roles,'actualFreezeSHA':hf(fd/'freeze.json'),'STOP':'Actual source isolated owner visible challenge absent; source-only qualification renders not archived as comparison; no candidate scoring or rendering.'});print('actual visibility STOP',hf(out/'qualification-stop.json'));return
 dst=out/'private-rgb';dst.mkdir();results={};ims={}
 for k in TARGETS:
  eq,ov,ids,iso,cam,e=inspections[k];r=roles[k];f=fr['cases'][k];truth=c['truth'][k];body=b['truth'][k]
  dz={}
  for j,z in f['arms'].items():
   p=fd/f'{k}-{j}-delta.npy';assert hf(p)==z['actualCandidateFileSHA'];d=np.load(p);assert ah(d)==z['actualCandidateDPSHA'];dz[j]=d
  assert np.array_equal(dz['A'][~eq],dz['B'][~eq])
  act=(np.linalg.norm(truth,axis=1)>.00005)|np.any(np.stack([np.linalg.norm(z,axis=1)>.00005 for z in dz.values()]),axis=0);sel=act[c['T']].any(1);r['actualTrueCandidateActiveUnionV']=int(act.sum());r['actualSelectedNativePhysicalT']=int(sel.sum())
  res={j:{'significantExactOverlap':stat((d-truth)[ov]),'actualNativeActiveUnion':stat((d-truth)[act]),'allGarmentNativeV':stat(d-truth),'outsideExactOverlapActive':stat((d-truth)[act&~eq]),'physical':{},'views':{}}for j,d in dz.items()};r['actualSourcePhysical']={};r['actualSourcePairIDs']={}
  for w in (.5,1.):
   bp=b['P']+w*body;base=phys(bp,c['P']+w*truth,b['T'],c['T'],sel);r['actualSourcePhysical'][str(w)]={i:len(v)for i,v in base.items()};r['actualSourcePairIDs'][str(w)]={i:sorted(v)for i,v in base.items()}
   for j,d in dz.items():res[j]['physical'][str(w)]=delta(base,phys(bp,c['P']+w*d,b['T'],c['T'],sel))
  p0=c['P']+truth;bp=b['P']+body;scores={};r['sourceViews']={};modes=(('full',fullcam,None),('local',cam,None),('isolated',cam,iso))
  for m,ca,isolated in modes:
   for y in HELD:
    key=m+'_'+str(y);T=source_reads[k,y]if m=='isolated'else scene_render(g,bp,p0,y,ca['center'],ca['span'],isolated)
    p=dst/f'{k}-{m}-{y}-T.png';Image.fromarray(T[0]).save(p);r['sourceViews'][key]={'sourceIncidentVisiblePixels':visible(T[1],ids),'actualSourceRGBPNG':hf(p)}
    if y in (-65,35):ims[k,m,y,'T']=T[0]
    for j,d in dz.items():
     z=scene_render(g,bp,c['P']+d,y,ca['center'],ca['span'],isolated);sc=score(T,z,ids);pa=dst/f'{k}-{m}-{y}-{j}.png';Image.fromarray(z[0]).save(pa);sc['actualCandidateRGBPNG']=hf(pa);res[j]['views'][key]=sc
     if y in (-65,35):ims[k,m,y,j]=z[0]
  r['actualIsolatedEligibleYaws']=e
  for j,z in res.items():
   ev=[z['views']['isolated_'+str(y)]for y in e];z['meanIsolatedIncidentIoU']=float(np.mean([x['actualOverlapIncidentIoU'] for x in ev])) if all(x['actualOverlapIncidentIoU']is not None for x in ev)else None
   z['meanIsolatedIncidentDepthMM']=float(np.mean([x['actualCommonIncidentDepthMAEMM']for x in ev])) if all(x['actualCommonIncidentDepthMAEMM']is not None for x in ev)else None
   z['meanAssembledLocalCropIoU']=float(np.mean([z['views']['local_'+str(y)]['actualFullCropForegroundIoU']for y in HELD]))
   z['novelOccurrences']={i:sum(x[i]['new']for x in z['physical'].values())for i in ('self','body','degenerate')}
   u=z['actualNativeActiveUnion'];n=z['significantExactOverlap'];gs={'actualSourceChallengeQualified':True,'originalNativeActiveRMSP95':u['RMSMM']<=.25 and u['p95MM']<=.5,'nativeSignificantOverlapRMS':n['RMSMM']<=.1,'actualIsolatedIncidentIoUAndDepth':z['meanIsolatedIncidentIoU']is not None and z['meanIsolatedIncidentIoU']>=.98 and z['meanIsolatedIncidentDepthMM']is not None and z['meanIsolatedIncidentDepthMM']<=.5,'actualSourceRelativeStrictDegenerateZeroNovel':all(v==0 for v in z['novelOccurrences'].values()),'originalNativeAttrAndSourceOutsideOverlapUnchanged':True}
   z['gates']=gs;z['absolutePass']=all(gs.values())
  r.update(res);results[k]=r;print(k,'actual overlap A/B',[res[j]['significantExactOverlap']['RMSMM']for j in ('A','B')],'active A/B',[res[j]['actualNativeActiveUnion']['RMSMM']for j in ('A','B')],'strict A/B',[res[j]['novelOccurrences']for j in ('A','B')],'pass',[res[j]['absolutePass']for j in ('A','B')],flush=True)
 avg=lambda k,a:float(np.mean([r[a][k]['RMSMM']for r in results.values()]))
 active={a:avg('actualNativeActiveUnion',a)for a in ('A','B')};over={a:avg('significantExactOverlap',a)for a in ('A','B')}
 gain=lambda z:1-z['B']/z['A']if z['A']>1e-12 else None
 ga,go=gain(active),gain(over);counts={j:sum(int(r[j]['absolutePass'])for r in results.values())for j in ('A','B')}
 gi={'twoActualSourceQualified':len(results)==2,'meanOverlapGain50And1MM':bool(go is not None and go>=.50 and over['A']-over['B']>=1.),'meanActiveGain20And025MM':bool(ga is not None and ga>=.20 and active['A']-active['B']>=.25),'perCaseNativeActiveNoninferiority':all(r['B']['actualNativeActiveUnion']['RMSMM']<=r['A']['actualNativeActiveUnion']['RMSMM']+.1 for r in results.values()),'isolationVisibilityDepthNoninferior':all(r['B']['meanIsolatedIncidentIoU'] is not None and r['A']['meanIsolatedIncidentIoU'] is not None and r['B']['meanIsolatedIncidentIoU']>=r['A']['meanIsolatedIncidentIoU']-.01 and r['B']['meanIsolatedIncidentDepthMM']is not None and r['A']['meanIsolatedIncidentDepthMM']is not None and r['B']['meanIsolatedIncidentDepthMM']<=r['A']['meanIsolatedIncidentDepthMM']+.1 for r in results.values()),'actualAssembledLocalNoninferiority':all(r['B']['meanAssembledLocalCropIoU']>=r['A']['meanAssembledLocalCropIoU']-.005 for r in results.values()),'sourceRelativePhysicalNonincreaseAndZeroBDeg':all(sum(r['B']['novelOccurrences'][k]for r in results.values())<=sum(r['A']['novelOccurrences'][k]for r in results.values()) for k in ('self','body'))and all(r['B']['novelOccurrences']['degenerate']==0 for r in results.values()),'absolutePassNoninferior':counts['B']>=counts['A']}
 boards={m:board(out,ims,m)for m in ('full','local','isolated')}
 z={'actualFreezeSHA':hf(fd/'freeze.json'),'actualOriginalIndependentNativeTargetAndNeutralDecodeExact':True,'actualOriginalSourceArchiveUnchanged':hf(S/'private/Akane_1.1_patch.zip')=='26b728809cccd7aa3e8c7746a5b0a4c0dd6528cd22b1e80da375bc14348bed36','cases':results,'relative':{'gates':gi,'pass':all(gi.values()),'meanActiveRMSMM':active,'activeGain':ga,'meanSharedRMSMM':over,'sharedGain':go,'absolutePassCount':counts},'actualBoardsSHA':boards,'elapsedS':time.monotonic()-start,'scope':'One original source actual bilateral author shape composition on hidden inner garment context, two known unilateral patterns; actual source original matching Body bilateral host only evaluator, no source avatar geometry change, no wardrobe inference/physical deletion/prefab/runtime/art claim.'}
 wr(out/'result.json',z);print('actual result',hf(out/'result.json'),z['relative'],flush=True)
if __name__=='__main__':main()
