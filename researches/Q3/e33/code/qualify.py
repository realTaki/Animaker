"""Only genuine native full-context visibility and observed-pixel triangulation. STOP before fit."""
import argparse, time
from pathlib import Path
import numpy as np
from source import *
from render_views import Camera,raster,clay
from PIL import Image,ImageDraw,ImageFont
S=768
TRAIN=((0,0),(45,0),(90,0),(135,0),(180,0),(225,0),(270,0),(315,0),(0,25),(45,-25),(225,25),(270,-25),(315,25),(0,-25),(225,-25),(315,-25))
HELD=((22,12),(112,-12),(157,16),(202,-12),(247,14),(292,-16),(337,11))
STAMP=[r for r in range(2,38) if r%4];HOLD=[r for r in range(4,37,4)]
BINS=((2,10),(11,19),(20,28),(29,37))
class Rays:
 def __init__(self,cam,P,F):
  self.tri=cam(P)[F];self.lo=self.tri[:,:,:2].min(1);self.hi=self.tri[:,:,:2].max(1);self.a=self.tri[:,0,:2];self.u=self.tri[:,1,:2]-self.a;self.v=self.tri[:,2,:2]-self.a;self.det=self.u[:,0]*self.v[:,1]-self.u[:,1]*self.v[:,0]
 def hits(self,xy):
  ids=np.where((self.lo[:,0]<=xy[0]+1e-8)&(self.hi[:,0]>=xy[0]-1e-8)&(self.lo[:,1]<=xy[1]+1e-8)&(self.hi[:,1]>=xy[1]-1e-8)&(abs(self.det)>1e-12))[0]
  if not len(ids):return np.empty(0,int),np.empty(0,float)
  w=np.asarray(xy)-self.a[ids];u=self.u[ids];v=self.v[ids];de=self.det[ids];b=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/de;c=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/de;a=1-b-c;valid=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)
  ids=ids[valid];z=np.c_[a[valid],b[valid],c[valid]]
  return ids,np.einsum('ni,ni->n',z,self.tri[ids,:,2]) if len(ids) else np.empty(0,float)
def strict(cam,rays,owner,hit,point):
 x,y,z=cam(point[None,:])[0];ix=int(np.floor(x));iy=int(np.floor(y))
 if not (0<=ix<S and 0<=iy<S):return None,'outside'
 ids,de=rays.hits([x,y])
 if not len(ids):return None,'no_exact_ray'
 near=float(de.max())
 if abs(near-z)>1e-7 or not np.any((abs(de-near)<=1e-7)&(owner[ids]==TARGET)):return None,'hidden_exact'
 fi=hit[iy,ix]
 if fi<0 or owner[fi]!=TARGET:return None,'pixel_not_owned'
 return [ix+.5,iy+.5],'strict_visible'
def triangulate(cams,obs):
 ii=sorted(map(int,obs));nc=len(ii)
 if nc<2:return {'qualified':False,'views':nc}
 cc=[cams[i]for i in ii];xy=np.array([obs[str(i)]for i in ii]);A=np.vstack([c.axes[:2]for c in cc]);v=np.hstack([np.array([p[0]-S/2,S/2-p[1]])*c.span/S+c.target@c.axes[:2].T for c,p in zip(cc,xy)])
 rank=int(np.linalg.matrix_rank(A));cond=float(np.linalg.cond(A));q=np.linalg.lstsq(A,v,rcond=None)[0];proj=np.vstack([c(q[None,:])[0,:2]for c in cc]);rms=float(np.sqrt(np.mean((proj-xy)**2)))
 angles=[float(np.degrees(np.arccos(np.clip(a.axes[2]@b.axes[2],-1,1))))for i,a in enumerate(cc)for b in cc[i+1:]];eff=max(min(z,180-z) for z in angles);ok=rank==3 and cond<=4 and rms<=1.25 and eff>=30
 return {'qualified':bool(ok),'views':nc,'rank':rank,'condition':cond if np.isfinite(cond)else None,'max_effective_parallax_deg':eff,'reprojection_RMS_px':rms,'position':q}
def main(source,out):
 t=time.monotonic();D=Path(out);D.mkdir(parents=True,exist_ok=True);m,V,TG,used,rows,ul,vl,CP,CF,OWN=native(source)
 assert len(rows)==40 and len(ul)==4 and len(vl)==40 and all(len(x)==1 for row in rows for x in row)
 r=np.array([[x[0]for x in row]for row in rows]);R=r[:,:3];assert np.all(r[:,0]==r[:,3]) and len(np.unique(R))==120 and set(R.ravel())==set(used)
 E,ct=np.unique(np.sort(np.vstack([TG[:,[0,1]],TG[:,[1,2]],TG[:,[2,0]]]),axis=1),axis=0,return_counts=True);es=set(map(tuple,E));paths=[sum(tuple(sorted(a))in es for a in zip(R[:-1,i],R[1:,i]))for i in range(3)];rings=sum(all(tuple(sorted((row[i],row[(i+1)%3])))in es for i in range(3))for row in R)
 exact=len(TG)==236 and len(used)==120 and np.all(ct==2) and len(used)-len(E)+len(TG)==2 and paths==[39]*3 and rings==40
 assert exact and V[R[0]].mean(0)[1]>V[R[-1]].mean(0)[1]
 assert not set(STAMP)&set(HOLD) and not set(TRAIN)&set(HELD)
 center=(V[used].max(0)+V[used].min(0))/2;span=1.30*np.ptp(V[used],axis=0).max();cams=[Camera(center,span,y,p,size=(S,S))for y,p in TRAIN]
 marks={r0:{j:{}for j in range(3)}for r0 in STAMP};visible_counts=[];status={};images={}
 for i,c in enumerate(cams):
  rr=Rays(c,CP,CF);h,_,_=raster(c(CP),CF,c.size,False);tot=0
  for row in STAMP:
   for j in range(3):
    point=V[R[row,j]];pix,why=strict(c,rr,OWN,h,point);status[why]=status.get(why,0)+1
    if pix is not None:marks[row][j][str(i)]=pix;tot+=1
  visible_counts.append({'yaw':c.yaw,'pitch':c.pitch,'visible_marker_count':tot});print('train',i,c.yaw,c.pitch,'strict',tot,flush=True)
  # Annotated actual source context for private readback. no held views.
  if i in [0,1,5,6,7,8,11,12]:
   img=Image.fromarray(clay(CP,CF,h,c));draw=ImageDraw.Draw(img);palette=['#f34282','#16d5ca','#efb234']
   for row in STAMP:
    for j in range(3):
     pix=marks[row][j].get(str(i))
     if pix:draw.ellipse((pix[0]-3,pix[1]-3,pix[0]+3,pix[1]+3),fill=palette[j],outline='#172733')
   images[i]=img
 # Complete station requires all three actual visible multi-view marks, measured non-degenerate profile.
 packet=[];summ=[];cls=[];good=[];partial=0;gauge=span/S
 for row in STAMP:
  ts=[triangulate(cams,marks[row][j]) for j in range(3)];n=sum(t['qualified']for t in ts);partial+=int(0<n<3)
  usable=False;details={}
  if n==3:
   cls.append(row);p=np.array([t['position']for t in ts]);pair=[np.linalg.norm(p[a]-p[b])for a,b in ((0,1),(1,2),(2,0))];alt=np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))/max(pair)
   usable=min(pair)>2*gauge and alt>=gauge;details={'observed_min_pair_mm':float(min(pair)*1000),'observed_min_altitude_mm':float(alt*1000)}
   if usable:good.append(row)
  for j,t0 in enumerate(ts):
   # Only observed 2D pixels, not true source xyz or even estimated xyz. Held withheld.
   packet.append({'station_row':row,'rail':j,'pixels':marks[row][j],'observation_qualification':{k:v for k,v in t0.items()if k!='position'}})
  summ.append({'station_row':row,'qualified_rails':n,'strict_observed_rail_view_counts':[len(marks[row][j])for j in range(3)],'complete':bool(n==3),'usable':bool(usable),**details})
 bc=[int(sum(a<=r<=b for r in good))for a,b in BINS];gap=max(np.diff(good)) if len(good)>1 else 999
 gates={'exact_closed_40x3_native_chart':bool(exact),'full_native_context':len(CF)==52872 and int(np.sum(OWN==TARGET))==236,'training_held_station_view_disjoint':not set(STAMP)&set(HOLD) and not set(TRAIN)&set(HELD),'usable_complete_stations_ge12':len(good)>=12,'each_longitudinal_bin_ge2_complete':min(bc)>=2,'max_complete_station_gap_le6':gap<=6}
 rec={'source_sha256':SHA,'actual_native_owner':TARGET,'native_target_T':len(TG),'native_target_V':len(used),'native_complete_context_T':len(CF),'native_U_levels':len(ul),'native_V_rows':len(vl),'native_longitudinal_edges':paths,'native_ring_count':rings,'native_authored_clips':len(m.doc.get('animations',[])),'train_views':len(TRAIN),'unrendered_held_views':len(HELD),'unobserved_held_station_rows':len(HOLD),'training_station_candidates':len(STAMP),'native_marker_candidates':len(STAMP)*3,'observation_status_count':status,'view_counts':visible_counts,'qualified_marker_count':sum(r['qualified_rails']for r in summ),'complete_stations':len(cls),'usable_complete_stations':len(good),'partial_stations':partial,'usable_complete_per_bin':bc,'maximum_internal_gap_rows':int(gap)if len(good)>1 else None,'station_receipts':summ,'gates':{k:bool(v)for k,v in gates.items()},'qualified':bool(all(gates.values())),'held_rendered':False,'candidate_fit':False,'actual_capture_calculation_s':time.monotonic()-t}
 dump(D/'private-observed-markers.json',{'source_sha256':SHA,'camera':[c.describe()for c in cams],'train_marker_observations':packet,'candidate_domain_rows':[2,37],'held_split_only_count':len(HOLD)})
 rec['private_observation_sha256']=sha(D/'private-observed-markers.json')
 dump(D/'qualification.json',rec)
 B=Image.new('RGB',(4*420,2*445+62),(244,241,237));g=ImageDraw.Draw(B);ft=lambda n:ImageFont.load_default(size=n);g.text((12,8),'Actual Kimi native-context rail marker qualification',font=ft(26),fill='#22394a');g.text((12,38),'Only strict full-context visible source pixels; UV chart oracle; no hidden XYZ or held capture',font=ft(17),fill='#22394a')
 for j,(i,img) in enumerate(images.items()):
  x=j%4*420;y=j//4*445+62;B.paste(img.resize((420,420)),(x,y+24));g.text((x+5,y+4),f'Actual train {i} yaw{TRAIN[i][0]} pitch{TRAIN[i][1]} | {visible_counts[i]["visible_marker_count"]} strict',font=ft(15),fill='#22394a')
 B.save(D/'private-source-strict-board.jpg',quality=90)
 print({k:v for k,v in rec.items() if k not in ('station_receipts','view_counts')},flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');a=p.parse_args();main(a.source,a.out)
