"""Fixed actual full-context train source observation and qualifier only. No candidate or held source capture."""
from source import *
from render_views import Camera,raster,clay
import argparse,time,collections
from PIL import Image,ImageDraw,ImageFont
class Rays:
 def __init__(self,cam,P,F):
  self.tri=cam(P)[F];self.lo=self.tri[:,:,:2].min(1);self.hi=self.tri[:,:,:2].max(1);self.a=self.tri[:,0,:2];self.u=self.tri[:,1,:2]-self.a;self.v=self.tri[:,2,:2]-self.a;self.det=self.u[:,0]*self.v[:,1]-self.u[:,1]*self.v[:,0]
 def hits(self,xy):
  ids=np.flatnonzero((self.lo[:,0]<=xy[0]+1e-8)&(self.hi[:,0]>=xy[0]-1e-8)&(self.lo[:,1]<=xy[1]+1e-8)&(self.hi[:,1]>=xy[1]-1e-8)&(abs(self.det)>1e-12))
  if not len(ids):return ids,np.empty(0)
  w=np.asarray(xy)-self.a[ids];u=self.u[ids];v=self.v[ids];de=self.det[ids];b=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/de;c=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/de;a=1-b-c;valid=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9);ids=ids[valid];z=np.c_[a[valid],b[valid],c[valid]]
  return ids,np.einsum('ni,ni->n',z,self.tri[ids,:,2]) if len(ids)else np.empty(0)
def strict(cam,rays,owner,hit,point,target):
 x,y,z=cam(point[None,:])[0];ix=int(np.floor(x));iy=int(np.floor(y))
 if not (0<=ix<S and 0<=iy<S):return None,'outside'
 ids,de=rays.hits([x,y]);
 if not len(ids):return None,'no_exact_ray'
 near=float(de.max())
 if abs(near-z)>1e-7 or not np.any((abs(de-near)<=1e-7)&(owner[ids]==target)):return None,'hidden_exact'
 fi=hit[iy,ix]
 if fi<0 or owner[fi]!=target:return None,'pixel_not_owned'
 return [ix+.5,iy+.5],'strict_visible'
def triangulate(cams,obs):
 ii=sorted(map(int,obs));nc=len(ii)
 if nc<2:return None
 cc=[cams[i]for i in ii];xy=np.array([obs[str(i)]for i in ii]);A=np.vstack([c.axes[:2]for c in cc]);h=np.hstack([np.array([p[0]-S/2,S/2-p[1]])*c.span/S+c.target@c.axes[:2].T for c,p in zip(cc,xy)]);rank=np.linalg.matrix_rank(A);cond=np.linalg.cond(A)
 if rank<3 or cond>4:return None
 q=np.linalg.lstsq(A,h,rcond=None)[0];proj=np.vstack([c(q[None,:])[0,:2]for c in cc]);rms=float(np.sqrt(np.mean((proj-xy)**2)));ang=[float(np.degrees(np.arccos(np.clip(a.axes[2]@b.axes[2],-1,1))))for i,a in enumerate(cc)for b in cc[i+1:]];eff=max(min(z,180-z)for z in ang)
 return q if rms<=1.25 and eff>=30 else None

def side_qual(cams,markers,n,span):
 v=observation_matrix(cams,markers,n);rank=int(np.linalg.matrix_rank(v))if len(v)else 0;D2=np.diff(np.eye(6),n=2,axis=0);reg=np.kron(D2,np.eye(3))/20.;A=np.vstack([v/(span*1000/S),reg]);rg=int(np.linalg.matrix_rank(A));c=float(np.linalg.cond(A));observed=[r for r,p in markers.items()if p];quad=sorted(set(min(3,int(4*r/(n-1)))for r in observed));return {'observed_rows':len(observed),'scalar_observations':len(v),'observation_rank':rank,'regularized_rank':rg,'regularized_condition':c if np.isfinite(c)else None,'quartile_count':len(quad),'passes_rank_rows':len(observed)>=6 and len(v)>=12 and rank>=12 and rg==18 and c<=1e5 and len(quad)>=2}

def main(src,D):
 t0=time.monotonic();D=Path(D);pr=D/'private';pr.mkdir(exist_ok=True,parents=True,mode=0o700);m,V,ch,CP,CF,OWN,center,span=native(src);assert not set(TRAIN)&set(HELD);cams=[Camera(center,span,a,b,size=(S,S))for a,b in TRAIN];meta={};marks={};obs_status=collections.Counter();view_receipts=[];imgs=[]
 for k,d in ch.items():
  n,K=d['R'].shape;tr,hh=row_split(n);meta[k]={'native_point_count':d['V'],'native_T':d['T'],'native_rails':K,'native_rows':n,'train_rows':len(tr),'held_rows':len(hh)};assert set(tr).isdisjoint(hh)
  marks[k]={j:{r:{}for r in tr}for j in range(K)}
 for i,c in enumerate(cams):
  rays=Rays(c,CP,CF);h,_,_=raster(c(CP),CF,c.size,False);cnt={}
  for k,ss in marks.items():
   v=0
   for j,r0 in ss.items():
    for r,points in r0.items():
     pos=V[ch[k]['R'][r,j]];pix,why=strict(c,rays,OWN,h,pos,k);obs_status[why]+=1
     if pix is not None:points[str(i)]=pix;v+=1
   cnt[str(k)]=v
  view_receipts.append({'yaw':c.yaw,'pitch':c.pitch,'source_strict_visible_markers_by_owner':cnt});print('train',i,c.yaw,c.pitch,cnt,flush=True)
  if i in [0,1,2,3,4,5,6,7]:
   # Private actual source geometry-only image; annotation shows only actual strict-visible training markers.
   img=Image.fromarray(clay(CP,CF,h,c));d=ImageDraw.Draw(img);colors={55:'#db3978',56:'#2bbbc7',46:'#e2a629',47:'#807bdb'}
   for k,ss in marks.items():
    for r0 in ss.values():
     for r,pp in r0.items():
      if str(i)in pp:
       x,y=pp[str(i)];d.ellipse((x-3,y-3,x+3,y+3),fill=colors[k])
   imgs.append((i,img.resize((512,512))))
 # Choose candidate paired U rail using only observed triangulations, not hidden P or held rows.
 triang={k:{j:{r:triangulate(cams,p)for r,p in rows.items()}for j,rows in js.items()}for k,js in marks.items()};recs=[];fit_packet=[]
 for a,b in TARGETS:
  n=ch[a]['R'].shape[0];tr,held=row_split(n);candidates=[]
  for j,ra in triang[a].items():
   for l,rb in triang[b].items():
    common=[r for r in tr if ra[r]is not None and rb[r]is not None];quart=len(set(min(3,int(4*r/(n-1)))for r in common));
    if len(common)<4 or quart<3:continue
    diff=np.array([ra[r]*np.array([-1,1,1])-rb[r]for r in common])*1000.;rms=float(np.sqrt(np.mean(np.sum(diff**2,axis=1))))
    if rms>15:continue
    candidates.append({'left_rail':j,'right_rail':l,'observed_common_triangulated_rows':len(common),'common_quartiles':quart,'observed_reflected_rms_mm':rms})
  candidates.sort(key=lambda z:(z['observed_reflected_rms_mm'],z['left_rail'],z['right_rail']));rec={'owners':[a,b],'native_info':[meta[a],meta[b]],'observed_rail_pair_candidates':candidates,'candidate_rail_count':len(candidates),'selected':None,'pairing_gate':False,'actual_rank_gate':False,'actual_visibility_imbalance_gate':False}
  if candidates:
   z=candidates[0];rec['selected']=z
   ok=len(candidates)==1 or (candidates[1]['observed_reflected_rms_mm']>=1.2*z['observed_reflected_rms_mm'] and candidates[1]['observed_reflected_rms_mm']-z['observed_reflected_rms_mm']>=.5);rec['pairing_gate']=bool(ok);rec['unique_or_second_best_ratio']=None if len(candidates)==1 else float(candidates[1]['observed_reflected_rms_mm']/max(z['observed_reflected_rms_mm'],1e-12));rec['second_best_margin_mm']=None if len(candidates)==1 else float(candidates[1]['observed_reflected_rms_mm']-z['observed_reflected_rms_mm'])
   pL=marks[a][z['left_rail']];pR=marks[b][z['right_rail']];L=side_qual(cams,pL,n,span);R=side_qual(cams,pR,n,span);rec['per_side_observation']=[L,R];rec['actual_rank_gate']=bool(L['passes_rank_rows']and R['passes_rank_rows']);dif=abs(L['observed_rows']-R['observed_rows'])/len(tr);one_L=[r for r in tr if pL[r]and not pR[r]];one_R=[r for r in tr if pR[r]and not pL[r]]
   # Longest run of three one-sided eligible row sequence positions, not actual source hidden values.
   def gap(rows):
    q=set(rows);l=best=0
    for r in tr:l=l+1 if r in q else 0;best=max(best,l)
    return best
   imbalance=(dif>=.2 or max(gap(one_L),gap(one_R))>=3) and L['quartile_count']>=2 and R['quartile_count']>=2
   rec['actual_visibility_imbalance_gate']=bool(imbalance);rec['visibility_imbalance']={'observed_row_fraction_difference':dif,'left_only_rows':len(one_L),'right_only_rows':len(one_R),'left_only_max_train_run':gap(one_L),'right_only_max_train_run':gap(one_R)}
   fit_packet.append({'owners':[a,b],'rail_ids':[z['left_rail'],z['right_rail']],'native_row_count':n,'train_rows':tr,'held_rows':held,'observed_left_pixels':pL,'observed_right_pixels':pR})
  rec['qualified']=all(rec[k]for k in ['pairing_gate','actual_rank_gate','actual_visibility_imbalance_gate']);recs.append(rec);print('pair',rec,flush=True)
 dump(pr/'observed-training-packet.json',{'source_sha256':SHA,'camera_train':[c.describe()for c in cams],'pair_observations':fit_packet,'source_true_xyz_not_in_packet':True,'held_views_untouched_count':len(HELD)})
 board=Image.new('RGB',(4*512,2*535+62),(244,241,237));dd=ImageDraw.Draw(board);ft=lambda n:ImageFont.load_default(size=n);dd.text((12,8),'Actual native Miry paired hair rail source observations',font=ft(26),fill='#22394a');dd.text((12,39),'All actual training markers strictly visible in full geometry; four colors represent original native owners. No held.',font=ft(17),fill='#22394a')
 for j,(i,img)in enumerate(imgs):
  x=j%4*512;y=j//4*535+62;board.paste(img,(x,y+23));dd.text((x+3,y+3),f'Train yaw {TRAIN[i][0]}°, pitch {TRAIN[i][1]}°',font=ft(16),fill='#22394a')
 board.save(pr/'actual-source-training-board.jpg',quality=90)
 gate={'exact_actual_native_pairs_and_full_context':True,'fixed_disjoint_station_view_rosters':True,'both_actual_observed_correspondence_qualified':all(r['pairing_gate']for r in recs),'both_actual_rank_and_support_qualified':all(r['actual_rank_gate']for r in recs),'both_actual_support_imbalance_qualified':all(r['actual_visibility_imbalance_gate']for r in recs)}
 result={'source_sha256':SHA,'source_hair_T':int(np.sum(OWN>0)),'source_complete_T':len(CF),'actual_training_camera_count':len(TRAIN),'reserved_held_cameras_not_rendered':len(HELD),'native_scope':{str(k):v for k,v in meta.items()},'observation_status_counts':dict(obs_status),'train_camera_view_receipts':view_receipts,'pairs':recs,'gates':gate,'qualified':all(gate.values()),'held_rendered':False,'candidate_fit':False,'source_true_xyz_in_fit_packet':False,'private_observation_packet_sha256':sha(pr/'observed-training-packet.json'),'source_observation_wall_s':time.monotonic()-t0}
 dump(D/'qualification.json',result);print('GATES',gate,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();main(a.source,a.out)
