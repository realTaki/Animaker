from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;PRE=Path('${ANIMAKE_ORIGINAL_LOBE_QUALIFICATION}');R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa');sys.path.insert(0,str(R));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(PRE/'qualification.sha256')=='3e232d1ec25bcbe6f0e570968ba4a119ce560b26503e48b37a2fe02b4e73fd7c'
prior=json.load(open(PRE/'observed/actual-visible-semantic-table.json'))
d=np.load('${ANIMAKE_HAIR_SOURCE_QUALIFICATION}/private-native-hair.npz');p=d['P'];f=d['F'];l=d['physical_label'];G=f[l==2];u=np.unique(G);src=Path('${ANIMAKE_PRIOR_HAIR_RIDGE_STUDY}/private-Akane.vrm');assert sha(src)==prior['source_sha256']
pmin,pmax=p[u].min(0),p[u].max(0);center=(pmin+pmax)/2;span=float(max(pmax-pmin)*1.2);S=512;pix=span/S;y0,y1=pmin[1],pmax[1];cliptop=y0+.82*(y1-y0)
# Capture-side only: crop edge graph respecting the actual existing native source face topology.
v,inv=np.unique(p,axis=0,return_inverse=True);W=inv[G];keep=v[W][:,:,1].min(1)<cliptop;ids=np.where(keep)[0];H=W[ids]
E=np.sort(np.stack([H[:,[0,1]],H[:,[1,2]],H[:,[2,0]]],1),axis=2).reshape(-1,2)
ed,j,cnt=np.unique(E,axis=0,return_inverse=True,return_counts=True);o=np.repeat(np.arange(len(H)),3);i=np.argsort(j,kind='stable');jj=j[i];oo=o[i];sh=(jj[:-1]==jj[1:])&(v[ed[jj[:-1]],1].min(1)<cliptop)&(ed[jj[:-1],0]!=ed[jj[:-1],1]);pairs=np.c_[oo[:-1],oo[1:]][sh]
n,lab=connected_components(coo_matrix((np.ones(len(pairs)),tuple(pairs.T)),shape=(len(H),len(H))).tocsr(),directed=False);sizes=np.bincount(lab);qual={'num_cropped_components':int(n),'face_counts':sizes.tolist(),'crop_face_qualifies':bool(n==2 and min(sizes)>=20)}
print('capture oracle component qualification',qual,flush=True)
if not qual['crop_face_qualifies']:
 (D/'qualification.json').write_text(json.dumps({'status':'STOP','capture_qual':qual,'why':'clipped source branches not two substantial unambiguous edge components'},indent=2));raise SystemExit
order=sorted(range(n),key=lambda j:float(p[G[ids[lab==j]]][:,:,0].mean()));labels=np.zeros(len(G),'u1')
for i,j in enumerate(order):labels[ids[lab==j]]=i+1
m=PosedGLB(src);parts={a.name:a for a in m.parts()};cp=[p];cf=[f[l!=2]];off=len(p)
for n,j,name,r in m.surfaces():
 if r['material']==1:continue
 pp=parts[name];cp.append(pp.points);cf.append(pp.triangles+off);off+=len(pp.points)
cp=np.vstack(cp);cf=np.vstack(cf);cameras=[Camera(center,span,y,0,size=(S,S))for y in [0,45,315]]
qual['prior_camera_exact']=all(a.describe()==b for a,b in zip(cameras,prior['camera']));assert qual['prior_camera_exact']
maps=[];isol=[];visible=[];boards=[];filehash={};obsdir=D/'observed';obsdir.mkdir(exist_ok=True);private=D/'private';private.mkdir(exist_ok=True)
for i,c in enumerate(cameras):
 h,_,de=raster(c(p),G,c.size,False);hc,_,dc=raster(c(cp),cf,c.size,False);safe=(h>=0)&(de>dc+1e-8);iso=h>=0;yy=(S/2-np.arange(S)[:,None]-.5)*pix+center[1];crop=yy<=cliptop;safe&=crop;iso&=crop
 a=np.asarray(Image.open(PRE/f'observed/train-{i}-iso.png'))>0;b=np.asarray(Image.open(PRE/f'observed/train-{i}-visible.png'))>0
 assert np.array_equal(a,iso) and np.array_equal(b,safe)
 ow=np.zeros((S,S),'u1');ow[safe]=labels[h[safe]];assert np.array_equal(ow>0,safe)
 path=obsdir/f'owner-{i}.png';Image.fromarray(ow).save(path);filehash[path.name]=sha(path);maps.append(ow);isol.append(iso);visible.append(safe)
 base=clay(cp,cf,hc,c);z=clay(p,G,h,c);base[safe]=z[safe]
 for j,rgb in [(1,np.array([69,177,218])),(2,np.array([218,103,146]))]:base[ow==j]=np.uint8(base[ow==j]*.34+rgb*.66)
 boards.append(base)
qual['six_prior_masks_pixel_exact']=True;qual['unique_visible_owner_complete']=True;qual['visible_owner_pixels']=[{str(i):int((ow==i).sum())for i in [1,2]}for ow in maps]
rows=[]
def runs(mask):
 xi=np.flatnonzero(mask);return [] if not len(xi) else list(np.split(xi,np.where(np.diff(xi)>1)[0]+1))
for row in prior['source_observed_rows']:
 k=row['row'];t=row['fraction'];yworld=y0+t*(y1-y0);iy=int(np.floor(S/2-(yworld-center[1])/pix));record={'row':k,'visible_support':{},'per_view_observed_gap':[],'per_view_owner_interface':[]}
 for j in [1,2]:
  per=[]
  for i,(ow,iso)in enumerate(zip(maps,isol)):
   ps=runs(ow[iy]==j);b={'view':i,'interval_count':len(ps),'eligible':False,'pixels':int((ow[iy]==j).sum())}
   if len(ps)==1:
    lo,hi=int(ps[0][0]),int(ps[0][-1]);b['pixel_range']=[lo,hi];sides=[]
    for z in [lo-1,hi+1]:
     if z<0 or z>=S:sides.append('border')
     elif ow[iy,z]==3-j:sides.append('visible-owner-interface')
     elif not iso[iy,z]:sides.append('physical-exterior-projection')
     else:sides.append('unknown-context')
    b['edges']=sides;b['eligible']=len(ps[0])>=8 and all(s in ['visible-owner-interface','physical-exterior-projection']for s in sides)
   per.append(b)
  ii=[a['view']for a in per if a['eligible']];pairs=[]
  for a,b in itertools.combinations(ii,2):
   c=np.array([cameras[a].axes[0,[0,2]],cameras[b].axes[0,[0,2]]]);angle=min(abs(cameras[a].yaw-cameras[b].yaw),360-abs(cameras[a].yaw-cameras[b].yaw));rank=int(np.linalg.matrix_rank(c));cond=float(np.linalg.cond(c))
   if angle>=45 and rank==2 and cond<=3:pairs.append({'views':[a,b],'angular_baseline_deg':angle,'rank':rank,'condition':cond})
  name='L'if j==1 else'R';crest=row['source_visible_markers'].get(f'{name}-crest',{}).get('qualified',False);record['visible_support'][name]={'views':per,'eligible_pairs':pairs,'crest_exists':crest,'independent_visible_support':bool(pairs and crest)}
 for i,(ow,iso)in enumerate(zip(maps,isol)):
  inter=np.any(((ow[iy,:-1]==1)&(ow[iy,1:]==2))|((ow[iy,:-1]==2)&(ow[iy,1:]==1)))
  if inter:record['per_view_owner_interface'].append(i)
  v1=np.flatnonzero(ow[iy]==1);v2=np.flatnonzero(ow[iy]==2)
  if len(v1) and len(v2):
   if v1.max()<v2.min():mid=np.arange(v1.max()+1,v2.min())
   elif v2.max()<v1.min():mid=np.arange(v2.max()+1,v1.min())
   else:mid=np.array([],'i4')
   if len(mid)>=1 and np.all(~iso[iy,mid]):record['per_view_observed_gap'].append({'view':i,'actual_outside_target_pixels':int(len(mid))})
 record['row_image_y']=iy;rows.append(record)
both=sum(all(r['visible_support'][k]['independent_visible_support']for k in ('L','R'))for r in rows);n=len(rows);ownerCounts={k:sum(r['visible_support'][k]['independent_visible_support']for r in rows)for k in ('L','R')};seam=[sum(i in r['per_view_owner_interface']for r in rows)for i in range(3)];gp=[sum(any(x['view']==i for x in r['per_view_observed_gap'])for r in rows)for i in range(3)];cg=sum(len(r['per_view_observed_gap'])>=2 for r in rows);qual.update({'N':n,'paired_support_rows':both,'per_owner_independent_support_rows':ownerCounts,'visible_owner_interface_rows_per_view':seam,'observed_gap_rows_per_view':gp,'common_gap_rows_in_two_or_more_views':cg})
gates={'exact_visible_only_coverage':True,'independent_visible_support':both/n>=.70 and min(ownerCounts.values())/n>=.75,'visible_owner_interface':sum(x>=10 for x in seam)>=2 and all(all(z>0 for z in r.values())for r in qual['visible_owner_pixels']),'actual_distal_gap_support':cg>=4};qual['gates']=gates;qual['passed']=all(gates.values());out={'source_sha256':sha(src),'cameras':prior['camera'],'original_observation_receipt_sha256':sha(PRE/'observed/actual-visible-semantic-table.json'),'scope':'Only actual source-visible per-owner labeled pixels; source topology used only capture-side oracle. Bounds lower-dimensional visible support, not true full section width/depth or source material point correspondence. No fit/held.','owner_map_sha256':filehash,'observed_support_rows':rows};(obsdir/'visible-owner-profile-table.json').write_text(json.dumps(out,indent=2));(D/'qualification.json').write_text(json.dumps({'status':'PASS-QUALIFICATION-ONLY'if qual['passed']else'STOP','qualification':qual},indent=2))
board=Image.new('RGB',(3*S,S+75),(244,241,235));dr=ImageDraw.Draw(board);Fnt=lambda z:ImageFont.load_default(size=z);dr.text((9,8),'Actual Akane | same three native-visible semantic owner domains',fill='#203547',font=Fnt(26));dr.text((9,42),'Blue/pink = actual visible owner only; gray other native context, not hidden depth',fill='#203547',font=Fnt(17))
for i,b in enumerate(boards):
 im=Image.fromarray(b.copy());ad=ImageDraw.Draw(im)
 for r in rows:
  iy=r['row_image_y']
  for j,k in [(1,'L'),(2,'R')]:
   vv=r['visible_support'][k]['views'][i]
   if vv['eligible']:
    x0,x1=vv['pixel_range'];ad.line((x0,iy,x1,iy),fill='#faf8f2',width=1)
 board.paste(im,(i*S,75))
board.save(private/'actual-visible-owner-support.jpg',quality=92);print(json.dumps(qual,indent=2),flush=True)
