"""Actual source native OFF evaluator, after immutable complete-component sidecar. No changes to source/candidate."""
from neutral import *
from freeze import face_mask
from donor_probe import mesh_data
from base.qa.strict_crossing_gate import exact,cross_exact
from PIL import ImageDraw,ImageFont
import time
def physical(g,p,selected):
 f=g['clothes']['T'];bp=g['Body']['P'];bf=g['Body']['T'];ids=np.flatnonzero(selected);x=p[f[ids]];area=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)
 z=exact(p,f[ids],np.ones(len(ids),bool));z=ids[z]
 cross=cross_exact(p,f,bp,bf,selected_a=selected)
 return {'self':set(map(tuple,z.tolist())),'body':set(map(tuple,cross.tolist())),'degenerate':set(map(int,ids[np.flatnonzero(area<=1e-14)]))}
def allcounts(p):return {k:len(v)for k,v in p.items()}
def phy_receipt(a,b):return {k:{'A':len(a[k]),'B':len(b[k]),'newInB':len(b[k]-a[k]),'missingInB':len(a[k]-b[k]),'newOriginalIDs':sorted(b[k]-a[k]),'missingOriginalIDs':sorted(a[k]-b[k])}for k in a}
def mask(a):return np.any(a!=240,axis=2)
def metric(a,b,ha,hb):
 x=mask(a);y=mask(b)
 return {'ordinaryRGBMismatchPixels':int(np.any(a!=b,axis=2).sum()),'foregroundXORPixels':int((x^y).sum()),'foregroundIoU':float((x&y).sum()/max((x|y).sum(),1)),'originalVisibleFaceIDMismatchPixels':int((ha!=hb).sum()),'meanRGBAbsolute':float(abs(a.astype(np.int16)-b.astype(np.int16)).mean())}
def board(out,rows,img,local):
 n=300;views=(0,-75);W=8*(n+5)+16;H=72+len(rows)*(n+55)
 im=Image.new('RGB',(W,H),'#eef2f7');d=ImageDraw.Draw(im);font=lambda x:ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',x)
 d.text((9,8),'Actual authored geometry OFF vs reversible complete-component display state | '+('close'if local else 'full')+' held views',font=font(22),fill='#24394c')
 for j,y in enumerate(views):
  for k,x in enumerate(('ON','A stow','B inactive','restored ON')):d.text((9+(4*j+k)*(n+5),43),f'{y:+d}° {x}',font=font(16),fill='#24394c')
 for i,(key,r)in enumerate(rows.items()):
  yy=72+i*(n+55);d.text((9,yy),f'{key} | actual stow max {r["sourceAuthorMaxMotionMM"]:.2f} mm | native full geometry remains | exact held composite {r["exactPixelViews"]}/16 | gate {r["pass"]}',font=font(16),fill='#24394c')
  for j,y in enumerate(views):
   for k,a in enumerate(('ON','A','B','restored')):
    x=img[(key,'local'if local else'full',y,a)];im.paste(Image.fromarray(x).resize((n,n),Image.Resampling.LANCZOS),(9+(4*j+k)*(n+5),yy+25))
 fn=out/('actual-held-local.jpg'if local else'actual-held-full.jpg');im.save(fn,quality=92);return hashfile(fn)
if __name__=='__main__':
 t=time.monotonic();fd=D/'frozen'/'frozen-sidecar.json';frozen=json.loads(fd.read_text());assert hashfile(D/'protocol.md')==frozen['protocolSHA']
 raw,tx=source_bytes();assert sha(raw)==frozen['actualSourceFBXSHA']and sha(tx)==frozen['actualSourceTextureSHA'];g=load_neutral(raw);assert {k:digest(q)for k,q in g.items()}==frozen['actualOriginalNeutralAttributeIdentity']
 # Author source target displacement now read only in evaluator. Independent native source parser parity on invariant data.
 source=mesh_data(raw);assert all(np.array_equal(source[k][a],g[k][a])for k in g for a in ('P','T','TU','TN'))
 assert all(len(source[k]['skin'])==len(g[k]['skin']) and all(a[0]==b[0]and np.array_equal(a[1],b[1])and np.array_equal(a[2],b[2])for a,b in zip(source[k]['skin'],g[k]['skin']))for k in g)
 tex=texture(tx);q=g['clothes'];p=q['P'];full=np.ones(len(q['T']),bool);raw_on=physical(g,p,full)
 out=D/'evaluated';out.mkdir(exist_ok=False);imgs=out/'private-rgb';imgs.mkdir();results={};board_images={}
 for key,recipe in frozen['recipes'].items():
  off=face_mask(len(q['T']),recipe,'OFF');restored=face_mask(len(q['T']),recipe,'ON');support=np.zeros(len(q['P']),bool);support[recipe['nativeSparseVertexIDs']]=True
  a=source['clothes']['shapes'][key];assert np.isfinite(a).all()and a.shape==p.shape;P=p+a
  motion=float(np.linalg.norm(a,axis=1).max()*1000);outside_exact=bool(np.array_equal(P[~support],p[~support]))
  truequal=bool(motion>=1 and all(v==100. for v in np.asarray(q['sparse'][key]['fullWeights']).tolist())and outside_exact)
  active_v=np.unique(q['T'][off]);active_exact=bool(np.array_equal(P[active_v],p[active_v]))
  exact_on=bool(canonical(restored)==recipe['ONMaskSHA']==recipe['restoredONMaskSHA'])
  raw_a=physical(g,P,full);active_a=physical(g,P,off);active_b=physical(g,p,off)
  raw_active={'authoredStowFull':allcounts(raw_a),'unchangedNeutralFull':allcounts(raw_on),'authoredSameExplicitActiveDomain':allcounts(active_a),'neutralDisplaySameExplicitActiveDomain':allcounts(active_b),'rawStowComparedWithNeutralFullDescriptiveOnly':phy_receipt(raw_a,raw_on),'sourceStowToSameExplicitActiveDomainNotRepair':phy_receipt(raw_a,active_a),'sameActiveDomainAComparedWithB':phy_receipt(active_a,active_b)}
  visible_support=np.r_[np.zeros(len(g['Body']['T']),bool),~off];rows={}
  fixed=recipe['lockedLocalCamera'];abs_gate=[]
  for label,cam in (('full',{'center':FULL_CENTER,'span':FULL_SPAN}),('local',fixed)):
   for y in HELD:
    on,hon=render(g,tex,p,full,y,cam['center'],cam['span']);A,ha=render(g,tex,P,full,y,cam['center'],cam['span']);B,hb=render(g,tex,p,off,y,cam['center'],cam['span']);r,hr=render(g,tex,p,restored,y,cam['center'],cam['span'])
    count=lambda h:int(((h>=0)&visible_support[np.maximum(h,0)]).sum())
    ab=metric(A,B,ha,hb);rr=metric(on,r,hon,hr)
    z={'sourceNeutralONVisibleSupportPixels':count(hon),'actualAuthoredStowVisibleSupportPixels':count(ha),'BInactiveVisibleSupportPixels':count(hb),'restoredONVisibleSupportPixels':count(hr),'AOffVsBOff':ab,'originalONVsRestoredON':rr,'actualRGBSHA':{}}
    for k,x in (('ON',on),('A',A),('B',B),('restored',r)):
     fn=imgs/f'{key}-{label}-{y:+d}-{k}.png';Image.fromarray(x).save(fn);z['actualRGBSHA'][k]=hashfile(fn)
     if y in (0,-75):board_images[key,label,y,k]=x
    rows[f'{label}_{y:+d}']=z
  epx=sum(v['AOffVsBOff']['ordinaryRGBMismatchPixels']==0 for v in rows.values());eowner=sum(v['AOffVsBOff']['originalVisibleFaceIDMismatchPixels']==0 for v in rows.values())
  vismax=max(v['actualAuthoredStowVisibleSupportPixels']for v in rows.values())
  gates={'sourceActualEndpointQualification':truequal,'BRetainsOriginalSource':bool({k:digest(v)for k,v in g.items()}==frozen['actualOriginalNeutralAttributeIdentity'] and hashfile(Z)==frozen['sourceOriginalArchiveSHA']),'sameOriginalActiveGeometry':active_exact,'sourceStowedSupportAllInvisible':vismax==0,'exactHeldRGBAndForeground':all(v['AOffVsBOff']['ordinaryRGBMismatchPixels']==0 and v['AOffVsBOff']['foregroundXORPixels']==0 for v in rows.values()),'exactOriginalHeldVisibleFaceOwner':eowner==len(rows),'ONRestorationExactMasksAndHeldRGBAndOwner':bool(exact_on and all(v['originalONVsRestoredON']['ordinaryRGBMismatchPixels']==0 and v['originalONVsRestoredON']['originalVisibleFaceIDMismatchPixels']==0 for v in rows.values())),'optionalSameActiveContactDomainExact':all(v['newInB']==0 and v['missingInB']==0 for v in raw_active['sameActiveDomainAComparedWithB'].values())}
  res={'sourceNativeAuthorChannel':key,'sourceAuthorFullWeights':np.asarray(q['sparse'][key]['fullWeights']).tolist(),'sourceAuthorMaxMotionMM':motion,'sourceActualMovedV':int((np.linalg.norm(a,axis=1)>1e-9).sum()),'BInactiveNativeFaces':int((~off).sum()),'sourceActiveNativeVertices':len(active_v),'sourceActualDeltaSHA':canonical(a),'unchangedOriginalOutsideMetadataExact':outside_exact,'actualCameraViews':rows,'exactPixelViews':int(epx),'exactOriginalOwnerViews':int(eowner),'actualSourceStowMaxVisibleSupportPixels':int(vismax),'actualRawAndActivePhysical':raw_active,'gates':gates,'pass':all(gates.values())}
  results[key]=res;print(key,'motion',motion,'source stow visible max',vismax,'exact pixel/owner',epx,eowner,'physical',{k:v for k,v in raw_active.items()if isinstance(v,dict)and k in ('authoredStowFull','unchangedNeutralFull','authoredSameExplicitActiveDomain','neutralDisplaySameExplicitActiveDomain')},'pass',res['pass'],flush=True)
 boards={'heldFull':board(out,results,board_images,False),'heldLocal':board(out,results,board_images,True)}
 result={'originalSourceFBXSHA':frozen['actualSourceFBXSHA'],'sourceOriginalArchiveSHA':hashfile(Z),'actualNeutralSourceIdentityExactIndependentNativeParser':True,'frozenSidecarSHA':hashfile(fd),'protocolSHA':frozen['protocolSHA'],'partialOFFAbstentions':frozen['partialNativeControls'],'actualHeldYaws':list(HELD),'cases':results,'absolutePassCases':sum(r['pass']for r in results.values()),'boardSHA':boards,'seconds':time.monotonic()-t,'scope':'Source original FBX bytes untouched; original neutral P/I/UV/skin/full morph definitions retained. B optional complete-owner visibility state and explicit same active-domain contact comparison only; raw original geometry remains. No Unity runtime/prefab/collision repair/dynamics or deletion. Actual newly exposed author OFF endpoint source values evaluator only.'}
 wr(out/'evaluation.json',result);print('evaluationSHA',hashfile(out/'evaluation.json'))
