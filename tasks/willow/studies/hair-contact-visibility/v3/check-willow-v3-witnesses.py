"""Actual V3 known scene diagnostic. Read prior exact 56 groups; never fit/edit/render role."""
import argparse,sys,time,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt
from crossing_witness_visibility import strict_segments,OpaqueOrthographicView,RAY_NUM_M
P=argparse.ArgumentParser();P.add_argument('repo',type=Path);P.add_argument('role',type=Path);P.add_argument('out',type=Path);args=P.parse_args();repo,role,out=args.repo,args.role,args.out;out.mkdir(exist_ok=True);private=out/'private';private.mkdir(exist_ok=True)
sys.path.insert(0,str(repo/'base/qa'));from posed_glb import PosedGLB,join;from strict_crossing_gate import cross_exact;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();read=lambda p:json.loads(p.read_text());W=role/'willow-r2-v3.glb';assert sha(W)=='ca6abc5f821db0f68e2261af8af6cb5aa58e4eb11151455ece9674c24231c397'
inputs={'v3-contacts.json':'d5c6378ce5f4ab33a31ce18fa08e8c01b517a20c3b3209b59cee87582eec5f3a','v3-pose1-contacts.json':'dcb8c02429141cd0eb6131451b05a22c248b3837ec614529ed390085672c5206','v3-pose3-contacts.json':'a2ed0be98cfe0834f5f92820c5e96c850a294f2e580b1d5f2b81c2122ceb10ba','v3-visibility.json':'a94a4f17b3a6b453f73171246ca4efc11927e85a6a3baaf1d860eba91bf982a8','v3-checkpoint.sha256':'5fd72b8f0208816f74bb5b135d9b9250128b18246a460bb513c74f7e56305a5e'}
for f,h in inputs.items():assert sha(role/f)==h,f
model=PosedGLB(W);materialids={p.get('material',-1)for _,_,_,p in model.surfaces()};assert all(i>=0 and model.doc['materials'][i].get('alphaMode','OPAQUE')=='OPAQUE'for i in materialids)
prior_visibility=read(role/'v3-visibility.json');yaws=[0,45,90,135,180,225,270,315];assert [x['yaw']for x in prior_visibility['views']]==yaws
CENTER=[0,1.45,0];SPAN=.76;SIZE=(360,288);MARGIN=.00025;scalp_y=1.63;near_scalp_px=3;T=time.monotonic();poses=[];private_shas={};global_id_sets=[];panels={};top_all={};nper=len(yaws)
short=lambda x:x.removeprefix('Willow hair v2 | ').removesuffix('/0')
def group_record(c):return {'a':c['a'],'b':c['b'],'strict_pairs':c['count']}
def state3(row):return row['state']if row['state']in('covered','exposed')else 'unknown'
def zone(y):return 'upper_scalp'if y>=1.63 else 'mid_head'if y>=1.45 else 'lower'
for f in ['v3-contacts.json','v3-pose1-contacts.json','v3-pose3-contacts.json']:
 prior=read(role/f);assert prior['model_sha256']==sha(W) and prior['strict_hair_hair_pairs']==3178 and len(prior['hair_hair_rows'])==56
 pose=prior['pose'];parts=list(model.parts(clip=prior['clip'],time=prior['time']));names=[p.name for p in parts];by={p.name:p for p in parts};P3,F3,owner=join(parts);offset={n:int(np.searchsorted(owner,i))for i,n in enumerate(names)};hair={i for i,n in enumerate(names)if n.startswith('Willow hair v2 |')};assert len(parts)==81 and len(F3)==58796 and len(hair)==33
 assert sum(len(parts[i].triangles)for i in hair)==11276
 one=np.array([not p.two_sided for p in parts])[owner];facts=[];faceids=[];groups=[];local=[]
 for gi,old in enumerate(prior['hair_hair_rows']):
  a,b=by[old['a']],by[old['b']];ta=a.points[a.triangles];tb=b.points[b.triangles];la,ha=ta.min(1),ta.max(1);lb,hb=tb.min(1),tb.max(1)
  ma=((ha>=lb.min(0))&(la<=hb.max(0))).all(1);mb=((hb>=la.min(0))&(lb<=ha.max(0))).all(1)
  q=cross_exact(a.points,a.triangles,b.points,b.triangles,selected_a=ma,selected_b=mb);assert len(q)==old['count']and q[:8].tolist()==old['firstPairs'],(pose,old['a'],old['b'])
  cy=(ta[q[:,0]].mean(1)[:,1]+tb[q[:,1]].mean(1)[:,1])/2;assert int((cy>=1.63).sum())==old['upperScalpPairs'];assert int(((cy>=1.45)&(cy<1.63)).sum())==old['midHeadPairs'];assert int((cy<1.45).sum())==old['lowerPairs'];assert np.allclose([cy.min(),cy.max()],old['witnessYMinMax'],rtol=0,atol=1e-12)
  faceids.extend((q+[offset[a.name],offset[b.name]]).tolist());groups.extend([gi]*len(q));local.extend(q.tolist());facts.append(group_record(old))
 pairs=np.array(faceids,int);group=np.array(groups,int);local=np.asarray(local,int);assert len(pairs)==3178
 seg,valid,diag=strict_segments(P3,F3,pairs);assert len(seg)==3178;mid_y=np.where(valid,np.nanmean(seg[:,:,1],axis=1),np.nan);pairkeys=[(facts[g]['a'],facts[g]['b'],int(l[0]),int(l[1]))for g,l in zip(group,local)]
 global_id_sets.append(set(pairkeys));print(pose,'all strict pairs exact',len(pairs),'segments',int(valid.sum()),'max plane residual',float(np.nanmax(diag['maxPlaneResidualM'])),flush=True)
 private_seg=private/f'{pose}-segments.npz';np.savez_compressed(private_seg,face_pairs_global=pairs,local_face_pairs=local,group=group,segments_m=seg,qualified=valid);private_shas[private_seg.name]=sha(private_seg)
 viewres=[];allstates=[];view_private={};point_seen=defaultdict(set);nearby_seen=set();group_owner=defaultdict(Counter);group_blocker=defaultdict(Counter)
 for vi,yaw in enumerate(yaws):
  camera=Camera(CENTER,SPAN,yaw,0,size=SIZE);xyz=camera(P3);hit,bary,near=raster(xyz,F3,SIZE,one);hitvalid=hit>=0;own=owner[np.maximum(hit,0)];hmask=hitvalid&np.isin(own,list(hair));Y=(P3[F3[np.maximum(hit,0).ravel()],1]*bary.reshape(-1,3)).sum(1).reshape(SIZE);scalp=hitvalid&(own==names.index('head/0'))&(Y>=scalp_y);dist=distance_transform_edt(~scalp)if scalp.any() else None
  actual_counts={names[i]:int((hitvalid&(own==i)).sum())for i in hair};sc=int(scalp.sum())
  if pose=='rest':
   old=prior_visibility['views'][vi];assert sc==old['upper_scalp_pixels_y_ge_1p63']and int(hmask.sum())==old['hair_pixels']and actual_counts==old['visible_hair_counts']
  view=OpaqueOrthographicView(P3,F3,owner,camera,one,cover_margin_m=MARGIN);states=[];detail=[];markers=[];nearby=0;owner_match=0;front_counts=Counter();block_counts=Counter();reason=Counter();region=defaultdict(Counter);near_g=Counter()
  for i,(s,pair) in enumerate(zip(seg,pairs)):
   r=view.report(s,pair)if valid[i]else {'state':'unknown_segment'};st=state3(r);states.append(st);reason[r['state']]+=1;reg=zone(mid_y[i])if valid[i]else 'unknown_segment';region[reg][st]+=1;gi=group[i]
   if st=='covered':
    blocker=names[r['blocker_owner']];block_counts[blocker]+=1;group_blocker[gi][blocker]+=1
   elif st=='exposed':
    xy=np.array(r['projected_xy_px']);x,y=np.floor(xy).astype(int);assert 0<=x<SIZE[1] and 0<=y<SIZE[0]
    # Original pixel-center owner support is a descriptive context check only;
    # actual classification uses exact ray, not nearest-pixel visibility.
    nearpx=float(dist[y,x])if dist is not None else None;is_near=nearpx is not None and nearpx<=near_scalp_px;own_m=names[own[y,x]]if hitvalid[y,x]else None
    fo=names[r['front_owner']];front_counts[fo]+=1;group_owner[gi][fo]+=1;point_seen[i].add(yaw)
    owner_match+=int(own_m==fo);nearby+=int(is_near)
    if is_near:nearby_seen.add(i);near_g[gi]+=1
    world=(s[0]+r['t']*(s[1]-s[0])).tolist();detail.append({'pairIndex':i,'groupIndex':int(gi),'localFaceIDs':local[i].tolist(),'zone':reg,'actualWitnessM':world,'xy_px':xy.tolist(),'frontmostOwner':fo,'frontmostLocalFace':r['front_face']-offset[fo],'tiedOwners':[names[j]for j in r['tied_owner_ids']],'nearestGapM':r['nearest_gap_m'],'rasterPixelCenterOwner':own_m,'distanceToActualVisibleScalpPx':nearpx})
    markers.append((x,y,is_near))
  states=np.asarray(states);allstates.append(states);counts=Counter(states);assert sum(counts.values())==3178
  for gi,g in enumerate(facts):
   z=Counter(states[group==gi]);g.setdefault('perView',[]).append({'yaw':yaw,'exposed':int(z['exposed']),'covered':int(z['covered']),'unknown':int(z['unknown']),'exposedNearScalpPx':int(near_g[gi])})
  viewres.append({'camera':camera.describe(),'counts':{k:int(counts[k])for k in ('exposed','covered','unknown')},'reasonCounts':{k:int(v)for k,v in reason.items()},'byActualWitnessY':{k:{j:int(v[j])for j in ('exposed','covered','unknown')}for k,v in region.items()},'hairPixelCount':int(hmask.sum()),'actualVisibleScalpPixels':sc,'exposedWitnessesWithin3pxActualScalp':nearby,'exactRayVsPixelOwnerMatchCount':owner_match,'visibleFrontmostOwners':dict(front_counts),'coveredMidpointBlockingOwners':dict(block_counts)})
  view_private[str(yaw)]=detail
  if yaw in (0,315,270,180):
   img=clay(P3,F3,hit,camera);img[scalp]=[248,45,75];im=Image.fromarray(img);draw=ImageDraw.Draw(im)
   for x,y,ns in markers:
    c='#00c8f4' if not ns else '#ffdf00';draw.ellipse((x-1,y-1,x+1,y+1),fill=c)
   panels[(pose,yaw)]=im
  print(pose,yaw,'exposed/covered/unknown',dict(counts),'scalp',sc,'near',nearby,flush=True)
 state=np.asarray(allstates);ever=(state=='exposed').any(0);covered=(state=='covered').all(0);unknown=~(ever|covered);assert not (ever&covered).any()
 for gi,g in enumerate(facts):
  m=group==gi;g.update(exposedAnyView=int((m&ever).sum()),coveredEverySuppliedView=int((m&covered).sum()),unknownNoExposedAndNotAllCovered=int((m&unknown).sum()),exposedNearActualScalpAnyView=int(sum(group[i]==gi for i in nearby_seen)),allVisibleFrontmostOwners=dict(group_owner[gi]),allCoveredMidpointBlockers=dict(group_blocker[gi]))
  if (m&ever).any():g['exposedWitnessYMinMaxM']=[float(mid_y[m&ever].min()),float(mid_y[m&ever].max())]
  g['exposedByActualWitnessY']={z:int(sum(m[i]&ever[i] and valid[i] and zone(mid_y[i])==z for i in np.flatnonzero(m)))for z in ['upper_scalp','mid_head','lower']}
 poses.append({'pose':pose,'clip':prior['clip'],'time':prior['time'],'originalContactReceiptSHA':sha(role/f),'originalHairPairGroups56AllCountFirstFacePairsAndCentroidBandsExact':True,'strictTrianglePairs':len(pairs),'qualifiedFullSegments':int(valid.sum()),'maxEndpointPlaneResidualM':float(np.nanmax(diag['maxPlaneResidualM'])),'actualSegmentsLengthMM':{'min':float(np.nanmin(np.linalg.norm(seg[:,1]-seg[:,0],axis=1))*1000),'median':float(np.nanmedian(np.linalg.norm(seg[:,1]-seg[:,0],axis=1))*1000),'max':float(np.nanmax(np.linalg.norm(seg[:,1]-seg[:,0],axis=1))*1000)},'exposedAnyView':int(ever.sum()),'coveredEverySuppliedView':int(covered.sum()),'unknownNoExposedAndNotAllCovered':int(unknown.sum()),'exposedNearActualScalpAnyView':len(nearby_seen),'actualVisibleScalpPixelsSum':sum(v['actualVisibleScalpPixels']for v in viewres),'perView':viewres,'groups':sorted(facts,key=lambda x:(-x['exposedAnyView'],x['a'],x['b']))})
 pr=private/f'{pose}-visible-actual-witnesses.json';pr.write_text(json.dumps({'pose':pose,'groupOrder':[{k:v for k,v in g.items()if k in ['a','b','strict_pairs']}for g in facts],'views':view_private,'scope':'Private exact native segment sample coordinates and local face IDs for role iteration only. No source depth inference.'},separators=(',',':')));private_shas[pr.name]=sha(pr)
 print(pose,'summary',poses[-1]['exposedAnyView'],poses[-1]['coveredEverySuppliedView'],poses[-1]['unknownNoExposedAndNotAllCovered'],flush=True)
# Compact actual physical view board: four pre-existing source-comparison yaw cameras; all eight scored.
S=SIZE[1];H=SIZE[0];header=90;rowh=H+31;board=Image.new('RGB',(4*S+16,header+3*rowh+30),'#f2eee5');d=ImageDraw.Draw(board);font=lambda n:ImageFont.load_default(size=n)
d.text((8,8),'Willow V3 | actual intersection witnesses in fixed views',font=font(24),fill='#253440');d.text((8,39),'Cyan = qualified exact-ray exposed witness; yellow = within 3px of actual visible scalp; red = actual visible scalp.',font=font(15),fill='#253440');d.text((8,62),'Covered requires whole in-frame segment behind exact opaque geometry by >=0.25mm; unknown not drawn.',font=font(14),fill='#253440')
for row,p in enumerate(poses):
 for col,yaw in enumerate((0,315,270,180)):
  v=next(v for v in p['perView']if v['camera']['yaw_deg']==yaw);x=8+col*S;y=header+row*rowh;n=v['counts'];d.text((x+4,y),f"{p['pose']}  {yaw} deg  visible {n['exposed']} / scalp {v['actualVisibleScalpPixels']}",font=font(13),fill='#253440');board.paste(panels[(p['pose'],yaw)],(x,y+26))
d.text((8,board.height-23),'Native posed geometry, not source-depth truth; all 3,178 physical triangle pairs remain contacts.',font=font(14),fill='#253440');board.save(out/'actual-witness-board.jpg',quality=94,subsampling=0)
ids=[{'pose':p['pose'],'sameIDsAsRest':s==global_id_sets[0],'newVsRest':len(s-global_id_sets[0]),'goneVsRest':len(global_id_sets[0]-s)}for p,s in zip(poses,global_id_sets)]
result={'scope':'Actual frozen native Willow V3 56 prior named owner-pair groups at rest and native Idle 1s/3s, exact 3178 strict face pairs per pose. Opaque geometry only (all active materials verified OPAQUE). Fixed existing eight nominal orthographic owner-visibility views, actual complete in-frame strict-contact segment coverage proof by forward opaque triangle union with positive >=.25mm margin, exact-ray frontmost crossing face witness and no foreign owner depth tie; off-frame/incomplete/ambiguous abstain. A visible intersection witness is not necessarily a visually detectable defect, and covered never implies physically harmless or source-intended. No independent source depth/layer truth, no continuous motion claim, no geometry edit. Original per-view rest actual visible scalp masks replicated exactly for context. Native face IDs and raw witness positions retained privately for role builder only.','modelSHA':sha(W),'sourceInputHashes':inputs,'camera':{'target_m':CENTER,'picture_height_m':SPAN,'pixels':[SIZE[1],SIZE[0]],'yaws':yaws,'pitch':0},'coverGapM':MARGIN,'numericRayToleranceM':RAY_NUM_M,'scalpWorldYMinM':scalp_y,'nearScalpPx':near_scalp_px,'allActiveMaterialAlphaOpaque':True,'actualOriginalRestScalpAndOwnerCountsExact':True,'nativeFacePairSetsCompared':ids,'poses':poses,'privateEvidenceHashes':private_shas,'actualBoardSHA':sha(out/'actual-witness-board.jpg'),'dependencies':{q:sha(repo/'base/qa'/q)for q in ('posed_glb.py','strict_crossing_gate.py','render_views.py')},'elapsedSeconds':time.monotonic()-T}
(out/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print('DONE',result['elapsedSeconds'],[{'pose':p['pose'],'visible':p['exposedAnyView'],'covered':p['coveredEverySuppliedView'],'unknown':p['unknownNoExposedAndNotAllCovered'],'nearScalp':p['exposedNearActualScalpAnyView']}for p in poses],flush=True)
