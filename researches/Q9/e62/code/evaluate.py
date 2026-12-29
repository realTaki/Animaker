"""Evaluator-only actual source native pin shape after immutable source-host-derived A/B predictions."""
from source_model import *
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
import time
def geom(P,Q):
 e=np.linalg.norm(P-Q,axis=1)*1000
 return {'rmsMM':float(np.sqrt(np.mean(e**2))),'p95MM':float(np.percentile(e,95)),'maxMM':float(e.max())}
def edges(f):
 return np.unique(np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
def edge_delta(P,Q,f):
 e=edges(f);a=np.linalg.norm(P[e[:,0]]-P[e[:,1]],axis=1);b=np.linalg.norm(Q[e[:,0]]-Q[e[:,1]],axis=1)
 return float(np.max(abs(a-b)))
def physical(p,f,hostP,hostF):
 z=p[f];ar=np.linalg.norm(np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0]),axis=1)
 return {'self':set(map(tuple,exact(p,f,np.ones(len(f),bool)).tolist())),'host':set(map(tuple,cross_exact(p,f,hostP,hostF).tolist())),'degenerate':set(map(int,np.flatnonzero(ar<=1e-14)))}
def ordinary_mask(a):return np.any(a!=240,axis=2)
def mview(a,b,am,bm):
 a1=ordinary_mask(a);b1=ordinary_mask(b);both=(am|bm);n=int(both.sum())
 m={'sourcePinPixels':int(am.sum()),'candidatePinPixels':int(bm.sum()),'pinIoU':float((am&bm).sum()/n)if n else 1.,'localPinUnionOrdinaryRGBL1':float(abs(a.astype(np.int16)-b.astype(np.int16))[both].sum()/(765*n))if n else 0.,'wholeForegroundIoU':float((a1&b1).sum()/max((a1|b1).sum(),1)),'wholeOrdinaryRGBL1':float(abs(a.astype(np.int16)-b.astype(np.int16)).mean()/255)}
 m['pinCentroidDistancePX']=float(np.linalg.norm(np.argwhere(am).mean(0)-np.argwhere(bm).mean(0)))if am.any()and bm.any()else None
 return m
def board(out,rows,img,kind):
 n=300;heads=(0,35);im=Image.new('RGB',(6*(n+7)+16,69+len(rows)*(n+55)),'#edf1f6');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual native hair-pin host morph | source, A mean translation, B proper rigid orientation | '+kind,font=font(20),fill='#24394c')
 for j,y in enumerate(heads):
  for k,a in enumerate(('source','A','B')):d.text((9+(3*j+k)*(n+7),42),f'{y:+d}° {a} actual held',font=font(16),fill='#24394c')
 for i,(k,r)in enumerate(rows.items()):
  yy=69+i*(n+55);d.text((9,yy),f"{k} | A/B native RMS {r['A']['native']['rmsMM']:.2f}/{r['B']['native']['rmsMM']:.2f} mm | best native rigid floor {r['rigidRepresentationFloorOnly']['rigid']['rmsMM']:.3f}mm | pass {r['A']['pass']}/{r['B']['pass']}",font=font(16),fill='#24394c')
  for j,y in enumerate(heads):
   for kk,a in enumerate(('source','A','B')):
    x=img[k,kind,y,a];im.paste(Image.fromarray(x).resize((n,n),Image.Resampling.LANCZOS),(9+(3*j+kk)*(n+7),yy+24))
 fn=out/f'actual-held-{kind}.jpg';im.save(fn,quality=92);return hfile(fn)
if __name__=='__main__':
 t=time.monotonic();fd=D/'frozen';fr=json.loads((fd/'freeze.json').read_text());assert hfile(D/'protocol.md')==fr['protocolSHA']
 raw,tx=raw_source();assert sha(raw)==fr['actualOriginalSourceFBXSHA'];g=load_known(raw);assert {k:digest(v)for k,v in g.items()}==fr['sourceInputNeutralAttributeIdentity']
 # Actual selected native accessory target delta is first accessed in evaluator after immutable freeze.
 source=mesh_data(raw)
 for k in g:
  for a,b in (('P','P'),('T','T'),('UV','TU'),('N','TN'),('TM','TM')):assert np.array_equal(g[k][a],source[k][b]),(k,a)
  assert all(a[0]==b[0] and np.array_equal(a[1],b[1])and np.array_equal(a[2],b[2])for a,b in zip(g[k]['skin'],source[k]['skin']))and len(g[k]['skin'])==len(source[k]['skin'])
 p=g['C_hairpin']['P'];f=g['C_hairpin']['T'];tex=textures(tx);anchors=json.loads((D/'neutral-anchor-recipe-private.json').read_text());assert fr['actualNeutralAnchorRecipeSHA']==sha(json.dumps(anchors,sort_keys=True).encode())
 out=D/'evaluated';out.mkdir(exist_ok=False);dest=out/'private-rgb';dest.mkdir();boards={};rows={}
 cameras=(('full',HCENTER,HSPAN),('local',fr['fixedLocalCenter'],fr['fixedLocalSpan']))
 for key,case in fr['cases'].items():
  assert np.array_equal(g['Hair_front']['knownHost'][key],source['Hair_front']['shapes'][key]);delta=source['C_hairpin']['shapes'][key];actual=p+delta
  assert np.isfinite(actual).all()
  srcMax=float(np.max(np.linalg.norm(delta,axis=1))*1000);refs={};srcviews={};srcscene=scene(g,key,actual);hostP,hostF,nF=srcscene[-3:]
  ps=physical(actual,f,hostP,hostF)
  refBestR=p.copy();refBestT=p.copy();floorparts=[]
  for j,a in anchors.items():
   ix=np.asarray(a['pinVertexRows']);cx,cy,rot,sv=kabsch(p[ix],actual[ix]);refBestR[ix]=(p[ix]-cx)@rot+cy;refBestT[ix]=p[ix]+cy-cx
   floorparts.append({'part':j,'sourceActualRigidFloorMM':geom(refBestR[ix],actual[ix]),'sourceActualTranslationFloorMM':geom(refBestT[ix],actual[ix]),'actualNativeSourceBestRigidRotationDegDiagnosticOnly':float(np.degrees(Rotation.from_matrix(rot.T).magnitude()))})
  for label,center,span in cameras:
   for y in YAW:
    a,am=render(srcscene,tex,y,center,span);refs[label,y]=(a,am);boards[key,label,y,'source']=a if y in (0,35)else None
    fn=dest/f'{key}-{label}-{y:+d}-source.png';Image.fromarray(a).save(fn);srcviews[f'{label}_{y:+d}']={'actualSourcePinVisiblePixels':int(am.sum()),'actualSourceRGBSHA':hfile(fn)}
  eligible_keys=[f'local_{y:+d}'for y in YAW if srcviews[f'local_{y:+d}']['actualSourcePinVisiblePixels']>=25]
  source_ok=bool(srcMax>=1 and len(eligible_keys)>=3)
  r={'actualSourceNativeAuthorEndpoint':key,'actualSourcePinDeltaSHA':ah(delta),'actualSourceAuthorPinMaxMotionMM':srcMax,'actualSourceNativeEdgeLengthDifferenceMM':edge_delta(actual,p,f)*1000,'sourceActualPinnedVisibleLocalQualificationCount':len(eligible_keys),'sourceActualNativeEndpointQualified':source_ok,'sourceSelectedContextTriangles':int(nF),'actualSourceNativeOriginalPhysical':{k:len(v)for k,v in ps.items()},'actualSourceNativeOriginalPhysicalIDs':{k:sorted(v)for k,v in ps.items()},'sourceActualHeld':srcviews,'rigidRepresentationFloorOnly':{'rigid':geom(refBestR,actual),'translation':geom(refBestT,actual),'parts':floorparts}}
  for arm in ('A','B'):
   fn=fd/f'{key}-{arm}-P.npy';assert hfile(fn)==case[arm]['PFileSHA'];Q=np.load(fn);assert ah(Q)==case[arm]['nativeSourceNeutralPredictedPArraySHA'];sc=scene(g,key,Q)
   assert np.array_equal(sc[-3],hostP)and np.array_equal(sc[-2],hostF)and np.array_equal(sc[1],srcscene[1])and np.array_equal(sc[2],srcscene[2])
   ph=physical(Q,f,hostP,hostF);phrows={k:{'actual':len(v),'source':len(ps[k]),'new':len(v-ps[k]),'missing':len(ps[k]-v),'newNativeFaceIDs':sorted(v-ps[k])}for k,v in ph.items()}
   mm={}
   for label,center,span in cameras:
    for y in YAW:
     v,vm=render(sc,tex,y,center,span);a,am=refs[label,y];row=mview(a,v,am,vm)
     fn=dest/f'{key}-{label}-{y:+d}-{arm}.png';Image.fromarray(v).save(fn);row['actualCandidateRGBSHA']=hfile(fn);mm[f'{label}_{y:+d}']=row
     if y in (0,35):boards[key,label,y,arm]=v
   eligible=[mm[x]for x in eligible_keys];cent=[x['pinCentroidDistancePX']for x in eligible];good_cent=bool(cent and all(x is not None for x in cent))
   m_iou=float(np.mean([x['pinIoU']for x in eligible]))if eligible else None
   m_cent=float(np.mean(cent))if good_cent else None
   m_rgb=float(np.mean([mm[f'local_{y:+d}']['localPinUnionOrdinaryRGBL1']for y in YAW]));local_native=geom(Q,actual);rigid=edge_delta(Q,p,f)
   gates={'actualSourceEndpointQualified':source_ok,'originalSourceSameOtherNativePAndIUV':True,'nativeComponentRigidEdgeLengths':rigid<=1e-8,'nativePinRMS':local_native['rmsMM']<=2,'nativePinP95':local_native['p95MM']<=4,'heldSourcePinIoU':bool(m_iou is not None and m_iou>=.9),'heldSourcePinCentroid':bool(m_cent is not None and m_cent<=3),'heldPinUnionRGB':m_rgb<=.075,'sourceRelativePhysicalNoNew':all(v['new']==0 for v in phrows.values())}
   r[arm]={'native':local_native,'candidateNativeEdgeLengthResidualMM':rigid*1000,'sameKnownHostAndOtherNativeGeometry':True,'physical':phrows,'heldViews':mm,'meanQualifiedLocalPinIoU':m_iou,'meanQualifiedLocalPinCentroidPX':m_cent,'meanAllLocalUnionRGBL1':m_rgb,'meanFullForegroundIoU':float(np.mean([mm[f'full_{y:+d}']['wholeForegroundIoU']for y in YAW])),'gates':gates,'pass':all(gates.values())}
  rows[key]=r;print(key,'true max move',srcMax,'floor',r['rigidRepresentationFloorOnly']['rigid']['rmsMM'],[(a,r[a]['native']['rmsMM'],r[a]['meanQualifiedLocalPinIoU'],r[a]['meanQualifiedLocalPinCentroidPX'],{k:v['new']for k,v in r[a]['physical'].items()},r[a]['pass'])for a in ('A','B')],flush=True)
 aggregate={}
 for arm in ('A','B'):
  vals=[r[arm]for r in rows.values()];aggregate[arm]={'absolutePass':sum(x['pass']for x in vals),'meanNativeRMSMM':float(np.mean([x['native']['rmsMM']for x in vals])),'meanP95MM':float(np.mean([x['native']['p95MM']for x in vals])),'meanHeldQualifiedLocalPinIoU':float(np.mean([x['meanQualifiedLocalPinIoU']for x in vals]))if all(x['meanQualifiedLocalPinIoU']is not None for x in vals)else None,'meanHeldQualifiedLocalPinCentroidPX':float(np.mean([x['meanQualifiedLocalPinCentroidPX']for x in vals]))if all(x['meanQualifiedLocalPinCentroidPX']is not None for x in vals)else None,'meanHeldLocalUnionRGB':float(np.mean([x['meanAllLocalUnionRGBL1']for x in vals])),'newPhysicalOccurrences':{k:sum(x['physical'][k]['new']for x in vals)for k in ('host','self','degenerate')}}
 A,B=aggregate['A'],aggregate['B'];gain=1-B['meanNativeRMSMM']/A['meanNativeRMSMM']if A['meanNativeRMSMM']>1e-12 else 0
 gates={'BMeanRMSGain20Percent':gain>=.2,'NoCaseHarmRMS':all(r['B']['native']['rmsMM']<=r['A']['native']['rmsMM']+.5 for r in rows.values()),'HeldLocalPinIoUNoninferior':bool(B['meanHeldQualifiedLocalPinIoU']is not None and A['meanHeldQualifiedLocalPinIoU']is not None and B['meanHeldQualifiedLocalPinIoU']>=A['meanHeldQualifiedLocalPinIoU']-.02),'AbsolutePassCountNoninferior':B['absolutePass']>=A['absolutePass'],'NoIncreasedNovelPairOccurrences':sum(B['newPhysicalOccurrences'].values())<=sum(A['newPhysicalOccurrences'].values())}
 boardsha={kind:board(out,rows,boards,kind)for kind in ('full','local')}
 res={'actualOriginalSourceFBXSHA':fr['actualOriginalSourceFBXSHA'],'originalSourceArchiveSHA':hfile(Z),'sourceUnchangedIdentityAndKnownNativeHostActualReadback':True,'protocolSHA':fr['protocolSHA'],'frozenCandidateSHA':hfile(fd/'freeze.json'),'actualHeldAngles':list(YAW),'actualLocalCameraCenter':fr['fixedLocalCenter'],'actualLocalCameraSpan':fr['fixedLocalSpan'],'cases':rows,'aggregate':aggregate,'BRelativeMeanNativeRMSGain':gain,'BRelativeGates':gates,'BRelativeAll':all(gates.values()),'actualBoardSHA':boardsha,'actualElapsedS':time.monotonic()-t,'scope':'Actual native source-known host endpoint to distinct original pin author endpoint. Native original pin shape target first opened after both candidate freezes. Exact same existing body/hair context and nominal static source rig, relative crossings only, no Unity/export/captured motion/general attachment claim.'}
 wr(out/'evaluation.json',res);print('evaluationSHA',hfile(out/'evaluation.json'));print(json.dumps({'aggregate':aggregate,'relative':gates,'gain':gain},indent=2))
