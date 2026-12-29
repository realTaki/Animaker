"""Original-gauge native readback; one v2 candidate only, no score feedback."""
import sys,json,time,collections
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import *
repo,wd,src,v1=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import cross_exact
from render_views import Camera,raster,clay
from preflight import check,topo
T0=time.monotonic()
for mf in ('prereg.sha256','freeze.sha256'):
 for line in (wd/mf).read_text().splitlines():
  h,n=line.split('  ',1);assert sha(wd/n)==h,n
build=json.loads((wd/'build.json').read_text());obs=json.loads((wd/'observation.json').read_text());o=json.loads((wd/'central-observations.json').read_text())
assert sha(src)==build['sourceSHA']==SOURCE_SHA
assert sha(v1)==build['v1SHA']=='ef211d8fbf46822d19ede5354e0754bd2ddf788a042388abe041f348cac38854'
assert sha(repo/obs['source_path'])==obs['source_sha256']==o['original_source_sha']
newfile=wd/'candidate.glb';assert sha(newfile)==build['candidateSHA']
old=PosedGLB(src);mid=PosedGLB(v1);new=PosedGLB(newfile)
assert new.file.bin[:len(mid.file.bin)]==mid.file.bin
for k in ('skins','animations','materials','images','textures','samplers'):
 assert new.doc.get(k)==mid.doc.get(k),k
for k in ('nodes','accessors','bufferViews'):
 assert new.doc[k][:len(mid.doc[k])]==mid.doc[k],k
for a,b in zip(mid.doc['scenes'],new.doc['scenes']):
 assert {k:v for k,v in a.items()if k!='nodes'}=={k:v for k,v in b.items()if k!='nodes'}
 assert b['nodes'][:len(a['nodes'])]==a['nodes']
A=native_surfaces(old);M=native_surfaces(mid);B=native_surfaces(new)
CENTER='central coat return/0';assert set(A)==set(M)and set(B)==set(M)|{CENTER}
assert all(M[n][2]==B[n][2]for n in M if n not in HEM)
unchanged=set(A)-set(SELECTED)
for n in HEM:
 a,b=arrays(old,A[n][2]),arrays(new,B[n][2]);p,q=A[n][2],B[n][2]
 assert all(np.array_equal(a[k],b[k])for k in a if k not in ('POSITION','NORMAL'))
 assert np.array_equal(old.triangles(n,p),new.triangles(n,q))
 assert np.max(abs(np.linalg.norm(b['NORMAL'],axis=1)-1))<2e-6
C=arrays(new,B[CENTER][2])
assert len(C['POSITION'])==120 and np.max(abs(np.linalg.norm(C['NORMAL'],axis=1)-1))<2e-6
for s in build['seam']:
 z=arrays(new,B[s['owner']][2]);a,b=s['ownerVertex'],s['panelVertex']
 for k in ('POSITION','JOINTS_0','WEIGHTS_0'):assert np.array_equal(z[k][a],C[k][b]),s
def posed(model,clip='rest',t=0):
 return {p.name:p for p in (model.parts()if clip=='rest'else model.parts(clip=clip,time=t))}
part=[posed(m)for m in [old,mid,new]]
active=[sum(len(x.triangles)for x in p.values())for p in part]
assert active==[59520,59520,59756]
assert all(np.array_equal(part[0][n].points,part[2][n].points)for n in unchanged)
def gap(parts,coat,hem):
 p=parts[coat].points[:408].reshape(24,17,3)[:,-1];h=parts[hem].points[:96].reshape(16,6,3).mean(1)
 a,b=p[:-1],p[1:];v=b-a;t=np.clip(np.einsum('nmi,mi->nm',h[:,None]-a[None],v)/np.einsum('mi,mi->m',v,v)[None],0,1);q=a[None]+t[...,None]*v[None]
 return np.linalg.norm(h[:,None]-q,axis=2).min(1)
prev=json.loads((wd/'baseline-physical.json').read_text());assert prev['source_sha256']==SOURCE_SHA
poses=[];topo_ok=True;contacts_ok=True;gap_ok=True;seam_ok=True
for (clip,t),prior in zip(POSES,prev['poses']):
 p0,p1,p2=[posed(m,clip,t)for m in [old,mid,new]]
 assert all(np.array_equal(p0[n].points,p2[n].points)for n in unchanged)
 assert all(np.array_equal(p1[n].points,p2[n].points)for n in COAT)
 x=p2[CENTER]
 seamerr=max(float(np.linalg.norm(x.points[s['panelVertex']]-p2[s['owner']].points[s['ownerVertex']]))for s in build['seam']);seam_ok&=seamerr<=1e-5
 phys=check(new,(clip,t));center_top=topo(x.points,x.triangles);phys['parts'][CENTER]=center_top
 topo_ok &= all(all(v[k]==0 for k in ('zero','open','over','wrong','fold170','strict_self'))for v in phys['parts'].values())
 pcross={};prohibited={}
 for n,y in p2.items():
  if n==CENTER:continue
  if not ((y.points.max(0)>=x.points.min(0))&(y.points.max(0)>=x.points.min(0))&(x.points.max(0)>=y.points.min(0))).all():continue
  z=cross_exact(x.points,x.triangles,y.points,y.triangles)
  if not len(z):continue
  witness=(x.triangles[z[:,0]]%60)//5;is_attach=np.all(witness<=2,axis=1)&(n in SELECTED)
  pcross[n]={'total':int(len(z)),'allowedTopOwner':int(is_attach.sum()),'prohibited':int((~is_attach).sum()),'centerFaceIDs':np.unique(z[:,0]).tolist(),'maxPanelRow':int(witness.max())}
  if np.any(~is_attach):prohibited[n]=int((~is_attach).sum())
 actual_pairs={k:v for k,v in phys['cross_pairs'].items()if CENTER not in k}
 increased={k:[prior['cross_pairs'].get(k,0),v]for k,v in actual_pairs.items()if tuple(k.split(' | '))not in OWN_HEM and v>prior['cross_pairs'].get(k,0)}
 novel=sorted(k for k in actual_pairs if k not in prior['cross_pairs'])
 contacts_ok &= not prohibited and not increased and not novel
 gaps=[]
 for cn,hn in zip(COAT,HEM):
  a,b,c=[gap(p,cn,hn)for p in [p0,p1,p2]];reg=float((c-a).max());gap_ok&=reg<=.001
  gaps.append({'owner':cn,'maxGapMm':[float(q.max()*1000)for q in (a,b,c)],'worstPerRingRegressionMm':reg,'meanGapMm':[float(q.mean()*1000)for q in (a,b,c)]})
 row={'clip':clip,'time':t,'priorCrossTotal':prior['cross_total'],'currentInheritedCrossTotal':sum(actual_pairs.values()),'currentInheritedCrossPairs':actual_pairs,'selectedPhysical':phys['parts'],'newPanelStrictPairs':pcross,'newPanelProhibited':prohibited,'increasedInheritedNonOwnHem':increased,'novelOtherPairs':novel,'seamMaxMm':seamerr*1000,'ownerHemGaps':gaps}
 poses.append(row);print(clip,'seam mm',seamerr*1000,'panel',pcross,'increased',increased,'gap',gaps,flush=True)
source=Image.open(repo/obs['source_path']).convert('RGB')
def render(parts,cam):
 pp=list(parts.values());P,F,owner=join(pp);v=cam(P);hit,bar,near=raster(v,F,cam.size,one_sided=np.array([not p.two_sided for p in pp])[owner]);own=np.where(hit>=0,owner[np.maximum(hit,0)],-1)
 leg=np.isin(own,[i for i,p in enumerate(pp)if p.name in ('leg R/0','leg L/0')])
 panel=np.isin(own,[i for i,p in enumerate(pp)if p.name==CENTER])
 coat=np.isin(own,[i for i,p in enumerate(pp)if p.name.startswith(('long coat tail','coat visible hem'))])|panel
 im=clay(P,F,hit,cam);tint=im.copy();tint[leg]=np.clip(tint[leg]*[.9,.65,.38],0,255).astype(np.uint8);tint[coat]=np.clip(tint[coat]*[.57,.79,.97],0,255).astype(np.uint8);tint[panel]=np.clip(im[panel]*[.52,.53,.58],0,255).astype(np.uint8)
 return {'leg':leg,'coat':coat,'panel':panel,'mask':hit>=0,'tint':Image.fromarray(tint)}
def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
rr=[];views=[];preserve=True;other_shape=True
for j,rect in enumerate(obs['raster_rects']):
 cam,ppm=camera(obs,j,rect,Camera);r=[render(p,cam)for p in part];views.append(r)
 l=[int(x['leg'].sum())for x in r]
 row={'view':j,'yaw':obs['camera_yaws'][j],'visibleLegPx':l,'wholeCropIoUOldV1':iou(r[0]['mask'],r[1]['mask']),'wholeCropIoUOldV2':iou(r[0]['mask'],r[2]['mask']),'legIoUOldV2':iou(r[0]['leg'],r[2]['leg']),'legAreaRelativeChange':abs(l[0]-l[2])/max(l[0],1),'newPanelVisiblePx':int(r[2]['panel'].sum())}
 if j<3:preserve &= row['legIoUOldV2']>=.97 and row['legAreaRelativeChange']<=.05
 if j in (1,2):other_shape &= row['wholeCropIoUOldV2']>=.97
 rr.append(row)
def count(r,rect,y,x0,x1,key):return int(r[key][y-rect[1],x0-rect[0]:x1-rect[0]].sum())
gray={};gray_ok=True
for j in (0,3):
 rows=[];rect=obs['raster_rects'][j];r=views[j]
 for y,x0,x1 in o['readback_gray_intervals'][str(j)]:
  cov=[count(a,rect,y,x0,x1,'coat')for a in r];rows.append({'y':y,'x0':x0,'x1':x1,'totalGrayPixels':x1-x0,'actualCoatSupport':cov,'actualNewPanelSupport':count(r[2],rect,y,x0,x1,'panel')})
 totals=np.sum([a['actualCoatSupport']for a in rows],0);gray_ok&=totals[2]-max(totals[:2])>=30
 gray[str(j)]={'intervals':rows,'totalTarget':sum(a['totalGrayPixels']for a in rows),'coatSupport':totals.tolist(),'gainOverOld':int(totals[2]-totals[0]),'gainOverV1':int(totals[2]-totals[1])}
skin={};rect=obs['raster_rects'][3];r=views[3];center=obs['camera_anchors'][3][0]*1536/1350
for y,x0,x1 in obs['rear_visible_skin_check_intervals']:
 side='left'if (x0+x1)/2<center else 'right';skin.setdefault(side,np.zeros(3,int));skin[side]+=np.array([count(a,rect,y,x0,x1,'leg')for a in r])
skin_gain=sum(int(v[2]-v[0])for v in skin.values());skin_ok=skin_gain>=20 and all(v[2]>=v[0]for v in skin.values())
cam,ppm=camera(obs,3,obs['rear_fit_rect'],Camera);ys=np.array(obs['rear_visible_inner_rail_rows'])[:,0];err=[]
for p in part:
 a=[]
 for n,col in zip(COAT,[2,1]):
  actual,q=rail_projection(p[n].points,cam,obs['rear_fit_rect'],ys);a.extend(abs(actual-np.array(obs['rear_visible_inner_rail_rows'])[:,col]))
 err.append(float(np.mean(a)))
assert err[1]==err[2]
gates={'native_exact_identity_panel_seam':bool(seam_ok),'physical_closed_self_fold_zero':bool(topo_ok),'new_panel_and_other_named_contacts':bool(contacts_ok),'owner_hem_gap_regression_le1mm':bool(gap_ok),'prior_rear_source_rail_and_skin_gain':bool(skin_ok and err[2]<=.7*err[0]),'gray_support_front_and_rear_gain_ge30_vs_both':bool(gray_ok),'front_oblique_profile_skin_and_oblique_profile_shape_preserved':bool(preserve and other_shape)}
CW=270;H=318;WID=4*CW+20
out=Image.new('RGB',(WID,70+4*H+66),'#f4f1ed');d=ImageDraw.Draw(out);f='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf';title=ImageFont.truetype(f,22);txt=ImageFont.truetype(f,14)
d.text((10,7),'Willow | actual source-visible central coat return and owner hem transport',fill='#203847',font=title)
d.text((10,38),'Source / kept prior / rejected V1 / V2 native clay. Amber = skin; blue = coat; gray = new center drape.',fill='#304d63',font=txt)
for j,rect in enumerate(obs['raster_rects']):
 x=j*CW+10
 for k,im in enumerate([source.crop(rect),*[z['tint']for z in views[j]]]):
  y=70+k*H;label=['Source','Prior','V1','V2'][k]+f' {obs["camera_yaws"][j]}°'
  if k:label+=f" | leg {rr[j]['visibleLegPx'][k-1]} px"
  d.text((x,y),label,font=txt,fill='#243b4d');im=im.copy();im.thumbnail((CW-12,H-23));out.paste(im,(x+(CW-im.width)//2,y+21))
y=70+4*H
d.text((10,y+5),f"Gray support front {gray['0']['coatSupport']} and rear {gray['3']['coatSupport']} | rail {err[0]:.2f}→{err[2]:.2f}px | skin gain {skin_gain:+d}px.",font=txt,fill='#243b4d')
d.text((10,y+27),f"Native {active[-1]:,}T (+236), gates {sum(gates.values())}/{len(gates)}. Unknown depth and historical approximate registration; art scope separate.",font=txt,fill='#243b4d')
out.save(wd/'actual-clay-board.jpg',quality=94,subsampling=0,optimize=True)
result={'sourceSHA':sha(src),'v1SHA':sha(v1),'candidateSHA':sha(newfile),'activeTriangleCounts':active,'exactV1BINPrefix':True,'exactOriginalUnrelatedPosePositions':True,'eightExactOwnerP_J_WEndpoints':True,'poseReports':poses,'views':rr,'graySupport':gray,'rearSourceSkinSupport':{k:v.tolist()for k,v in skin.items()},'rearSourceSkinGain':skin_gain,'rearRailMAEPx':err,'gates':gates,'numericCount':sum(gates.values()),'overallNumeric':all(gates.values()),'boardSHA':sha(wd/'actual-clay-board.jpg'),'scope':'Actual role-level bounded follow-up. Approximate original source registration and visible gray intervals; depth inferred; three native samples, not continuous motion. No role whole-art acceptance.','elapsed_s':time.monotonic()-T0}
(wd/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps({k:result[k]for k in ('activeTriangleCounts','views','graySupport','rearSourceSkinSupport','rearSourceSkinGain','rearRailMAEPx','gates')},indent=2),flush=True)
