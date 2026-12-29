"""One fixed held owner-aware vs historical generic image-space scoring, no fitting."""
from pathlib import Path
import json,hashlib,time,numpy as np
from scipy import ndimage as ndi
from PIL import Image
D=Path(__file__).parent;E=D/'held-render';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();q=json.load(open(D/'source-qualification.json'));r=json.load(open(E/'receipt.json'));cfg=json.load(open(D/'config-held.json'));assert r['inputSHA256']=={k:v['sha256']for k,v in q['roles'].items()}
for line in (D/'held-prereg.sha256').read_text().splitlines():
 h,p=line.split(maxsplit=1);assert sha(D/p.strip())==h
O=D/'evaluation';O.mkdir(exist_ok=False)
def decode(a,cam):
 owner=a['owner'][:,:,0].astype(int)+256*a['owner'][:,:,1].astype(int);v=a['depth'].astype(float);d=v[:,:,0]/256+v[:,:,1]/65536+v[:,:,2]/16777216+v[:,:,3]/(255*16777216);Z=cam['near']+d*(cam['far']-cam['near']);n=a['normal'][:,:,:3].astype(float)/127.5-1.;n/=np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1e-20)
 return owner,d,Z,n
def slices(axis):
 a,b=[slice(None)]*2,[slice(None)]*2;a[axis],b[axis]=slice(1,None),slice(None,-1);return tuple(a),tuple(b)
def outline(owner,Z,N,prot,roi,H,mode):
 start=time.perf_counter();visible=owner>0;out=np.zeros(owner.shape,bool)
 for axis in (0,1):
  a,b=slices(axis);va,vb=visible[a],visible[b];both=va&vb;ex=va^vb;dz=abs(Z[a]-Z[b]);nd=(N[a]*N[b]).sum(-1)<np.cos(np.radians(50))
  if mode=='A':edge=ex|(both&((dz>.01*H)|nd))
  else:
   p=prot[a]|prot[b];strong=dz>.02*H;normal=nd&((owner[a]!=owner[b])|(dz>.0025*H));edge=ex|(both&(strong|(~p&((dz>.01*H)|normal))))
  out[a]|=edge;out[b]|=edge
 out=ndi.binary_dilation(out,iterations=1)&roi
 return out,time.perf_counter()-start
def true_edges(owner,Z,H,roi):
 valid=owner>0;ex=np.zeros(valid.shape,bool);must=np.zeros_like(ex);may=np.zeros_like(ex)
 for axis in (0,1):
  a,b=slices(axis);va,vb=valid[a],valid[b];both=va&vb;dz=Z[a]-Z[b];ex[a]|=va&~vb;ex[b]|=vb&~va
  must[a]|=both&(dz<-.02*H);must[b]|=both&(dz>.02*H)
  may[a]|=both&(dz<-.005*H);may[b]|=both&(dz>.005*H)
 for z in (ex,must,may):z[[0,-1]]=False;z[:,[0,-1]]=False
 return ex&roi,must&roi,may|ex
def width(ink,figure,contour):
 if not contour.any():return None
 _,idx=ndi.distance_transform_edt(~contour,return_indices=True);out=ink&~figure;yy,xx=np.where(out);cy,cx=idx[0][yy,xx],idx[1][yy,xx];reach=np.zeros(figure.shape);np.maximum.at(reach,(cy,cx),np.hypot(yy-cy,xx-cx));w=ndi.maximum_filter(reach,3)[contour]/2
 return np.percentile(w,[10,50,90]).tolist()if len(w)else None
def pct(c,n):return float(c/n)if n else None
rows=[];temporal=[];prior=None
for row in r['records']:
 c=row['sourceCase'];k=c['id'];s=q['roles'][c['role']];f=E/(k+'.npz');assert sha(f)==r['actualFrameNPZSHA256'][k];a=np.load(f);owner,depth,Z,N=decode(a,row['actualCamera']);valid=owner>0;known=sorted(set(np.unique(owner).tolist())-{0});meta={u['ownerID']:u for u in s['actualSemanticGroups']};head=valid&np.isin(owner,[i for i,x in meta.items()if x['group']!='context']);prot=valid&np.isin(owner,[i for i,x in meta.items()if x['protected']]);opt=valid&np.isin(owner,[i for i,x in meta.items()if x['group']in ['optical','mouth']]);roi=ndi.distance_transform_edt(~head)<=8;roi[:1]=False;roi[-1:]=False;roi[:,:1]=False;roi[:,-1:]=False
 H=s['actualHeadSkinHeightM'];ex,must,may=true_edges(owner,Z,H,roi);far=ndi.distance_transform_edt(~may)>8;zone=ndi.distance_transform_edt(~opt)<=.04*c['headPx']*2 if opt.any()else np.zeros_like(opt);metrics={};images={};masks={}
 guard={'allOwnerIDsKnown':all(i in meta for i in known),'ownerDepthMaskXOR':int(np.count_nonzero(valid!=(depth<.999))),'exactStockBackgroundOwnerZero':bool(np.all(a['color'][~valid,:3]==[247,244,238])),'actualVisibleHeadPxFine':int(head.sum()),'actualVisibleProtectedPxFine':int(prot.sum()),'actualVisibleOpticalMouthPxFine':int(opt.sum()),'actualOwnerIDsSeen':len(known),'actualNativeMorphRowsApplied':row['actualNativeMorphRowsApplied'],'actualActiveMorphMeshes':row['actualActiveMorphMeshes']}
 for name in ['A','B']:
  ink,t=outline(owner,Z,N,prot,roi,H,name);cover=ndi.distance_transform_edt(~ink)<=4;false=ink&far;w=width(ink,valid,ex);metrics[name]={'actualInkPxFine':int(ink.sum()),'actualExteriorTruePx':int(ex.sum()),'actualExteriorMissingPx':int((ex&~cover).sum()),'actualExteriorRecall':pct(int((ex&cover).sum()),int(ex.sum())),'actualInternalTruePx':int(must.sum()),'actualInternalMissingPx':int((must&~cover).sum()),'actualInternalTrueDepthRecall':pct(int((must&cover).sum()),int(must.sum())),'actualFalseInkPxFine':int(false.sum()),'actualFalseInkFraction':pct(int(false.sum()),int(ink.sum())),'actualFalseOpticalMouthZonePxFine':int((false&zone).sum()),'actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine':int((ink&opt).sum()),'actualAugmentedInkOnAllProtectedOwnerPxFine':int((ink&prot).sum()),'actualOutsideWidthP10P50P90OutputPx':w,'actualDetectorWallSeconds':t}
  rgb=a['color'].copy();rgb[ink,:3]=np.rint(.12*rgb[ink,:3]+.88*np.array([30,29,40])).astype('u1');metrics[name]['actualOriginalNativeRGBAOutsideInkExact']=bool(np.array_equal(rgb[~ink],a['color'][~ink]));images[name]=rgb;masks[name]=ink
  Image.fromarray(rgb).resize((320,320),Image.Resampling.LANCZOS).save(O/f'{k}-{name}.png')
 Image.fromarray(a['color']).resize((320,320),Image.Resampling.LANCZOS).save(O/f'{k}-native.png')
 # Actual source visible owner and false mask diagnostic. Distinct geometry owner truth, no source redraw.
 col=np.zeros(owner.shape+(3,),dtype='u1')+245;palette={'skin':[211,170,146],'hair':[105,150,195],'ear':[180,105,113],'optical':[136,80,195],'mouth':[216,122,165],'authored-detail':[45,130,90],'context':[180,180,180]}
 for i,x in meta.items():col[owner==i]=palette[x['group']]
 Image.fromarray(col).resize((320,320),Image.Resampling.NEAREST).save(O/f'{k}-owners.png');Image.fromarray((masks['A']&far).astype('u1')*255).resize((320,320),Image.Resampling.NEAREST).save(O/f'{k}-false-A.png');Image.fromarray((masks['B']&far).astype('u1')*255).resize((320,320),Image.Resampling.NEAREST).save(O/f'{k}-false-B.png')
 np.savez_compressed(O/f'{k}-outline-masks-private.npz',A=masks['A'],B=masks['B'],exterior=ex,depthMust=must,falseFar=far,protected=prot,optical=opt,roi=roi)
 if c.get('temporal'):
  if prior is not None:
   old,oz,on,om,prev=prior;both=(owner>0)&(old>0);changed=(owner!=old)|(both&(abs(Z-oz)>.001*H))|(both&((N*on).sum(-1)<np.cos(np.radians(5))));support=ndi.binary_dilation(changed,iterations=4)
   rt={name:int(((masks[name]^om[name])&~support).sum())for name in ['A','B']};temporal.append({'from':prev,'to':k,'actualObservedGeomChangeSupportPx':int(support.sum()),'actualUnsupportedInkTogglePxFine':rt})
  prior=(owner,Z,N,masks,k)
 o={'id':k,'role':c['role'],'case':c,'actualGBufferGuard':guard,'arms':metrics};rows.append(o)
 print(k,'A/B false',metrics['A']['actualFalseInkPxFine'],metrics['B']['actualFalseInkPxFine'],'opt',metrics['A']['actualFalseOpticalMouthZonePxFine'],metrics['B']['actualFalseOpticalMouthZonePxFine'],flush=True)
def agg(rr,name):
 z=[x['arms'][name]for x in rr];keys=['actualInkPxFine','actualExteriorTruePx','actualExteriorMissingPx','actualInternalTruePx','actualInternalMissingPx','actualFalseInkPxFine','actualFalseOpticalMouthZonePxFine','actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine','actualAugmentedInkOnAllProtectedOwnerPxFine']
 m={k:sum(x[k]for x in z)for k in keys};m['exteriorRecall']=1-m['actualExteriorMissingPx']/m['actualExteriorTruePx'];m['internalDepthRecall']=1-m['actualInternalMissingPx']/m['actualInternalTruePx'];m['falseInkFraction']=m['actualFalseInkPxFine']/m['actualInkPxFine'];m['actualMedianDetectorWallSeconds']=float(np.median([x['actualDetectorWallSeconds']for x in z]));m['actualMedianOutsideWidthOutputPx']=float(np.median([x['actualOutsideWidthP10P50P90OutputPx'][1]for x in z if x['actualOutsideWidthP10P50P90OutputPx']is not None]));return m
tot={a:agg(rows,a)for a in ['A','B']};roles={k:{a:agg([x for x in rows if x['role']==k],a)for a in ['A','B']}for k in q['roles']};A=tot['A'];B=tot['B'];gates={'G1_actualOpaqueGBufferAndVisibleProtectedDomain':all(x['actualGBufferGuard']['allOwnerIDsKnown']and x['actualGBufferGuard']['ownerDepthMaskXOR']==0 and x['actualGBufferGuard']['exactStockBackgroundOwnerZero']and x['actualGBufferGuard']['actualVisibleHeadPxFine']>0 for x in rows) and all(any(x['actualGBufferGuard']['actualVisibleOpticalMouthPxFine']>0 for x in rows if x['role']==k)for k in roles),'G2_allExteriorRecall995':all(x['arms']['B']['actualExteriorRecall'] is not None and x['arms']['B']['actualExteriorRecall']>=.995 for x in rows),'G3_trueDepthRecallNoninferior':B['internalDepthRecall']>=.95*A['internalDepthRecall']and all(x['arms']['A']['actualInternalTrueDepthRecall']is None or x['arms']['B']['actualInternalTrueDepthRecall']>=x['arms']['A']['actualInternalTrueDepthRecall']-.05 for x in rows),'G4_totalFalseInk40PctReduction':A['actualFalseInkPxFine']>0 and B['actualFalseInkPxFine']<=.6*A['actualFalseInkPxFine']and all(v['B']['actualFalseInkPxFine']<=v['A']['actualFalseInkPxFine']for v in roles.values()),'G5_falseVisibleOpticalMouthZone50PctReduction':A['actualFalseOpticalMouthZonePxFine']>0 and B['actualFalseOpticalMouthZonePxFine']<=.5*A['actualFalseOpticalMouthZonePxFine']and all(v['B']['actualFalseOpticalMouthZonePxFine']<=v['A']['actualFalseOpticalMouthZonePxFine']for v in roles.values()),'G6_addedInkOnOpticalMouth20PctReduction':A['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']>0 and B['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']<=.8*A['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']and all(v['B']['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']<=v['A']['actualAugmentedInkOnVisibleOpticalMouthOwnerPxFine']for v in roles.values()),'G7_outsideWidthNoninferiorPoint25px':all(x['arms']['A']['actualOutsideWidthP10P50P90OutputPx']is not None and x['arms']['B']['actualOutsideWidthP10P50P90OutputPx']is not None and abs(x['arms']['A']['actualOutsideWidthP10P50P90OutputPx'][1]-x['arms']['B']['actualOutsideWidthP10P50P90OutputPx'][1])<=.25 for x in rows),'G8_actualBlinkUnsupportedTogglesNonincrease':len(temporal)==4 and sum(x['actualUnsupportedInkTogglePxFine']['B']for x in temporal)<=sum(x['actualUnsupportedInkTogglePxFine']['A']for x in temporal) and all(x['actualUnsupportedInkTogglePxFine']['B']<=x['actualUnsupportedInkTogglePxFine']['A']+4 for x in temporal),'G9_actualUnchangedNativeRGBAOutsideInk':all(v['actualOriginalNativeRGBAOutsideInkExact']for x in rows for v in x['arms'].values())}
res={'scope':'Actual standard native same source color, observed true visible geometry buffers, no modified model or source artistic truth. New held actual 19 views/morph/clip states, all widths fine2x → output px. Physical true edge surrogate same e3 definitions restricted actual head ROI. Pilot mouth-specific owner unknown. Temporal actual Willow clip only.','actualPreregSHA256':sha(D/'held-prereg.sha256'),'actualQualifiedRestSHA256':sha(D/'gbuffer-qualification.json'),'actualHeldCaptureSHA256':sha(E/'receipt.json'),'actualCaptureWallSeconds':r['wallSeconds'],'results':rows,'aggregate':tot,'roles':roles,'qualifiedTemporalBlinkPairs':temporal,'gates':gates,'passed':sum(gates.values()),'total':len(gates),'strictPass':all(gates.values())}
(O/'result.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('TOTAL',tot,'GATES',gates,'temporal',temporal,flush=True)
