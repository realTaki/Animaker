"""Independent native held readback/strict geometry/source design metrics. No solver calls."""
import sys,json,time,hashlib,collections
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from constants import *
sys.path.insert(0,str(CANON/'base/qa'))
from posed_glb import PosedGLB,join
from strict_crossing_gate import exact,cross_exact
sys.path.insert(0,'${ANIMAKE_RASTER_BUILD_ROOT}')
from render import render
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
frames=sorted(set(HELD+REST_CHECK));BOARD_FRAMES=[18,41,82,147]
def norm(x):return np.linalg.norm(x,axis=-1)
def rms(x):return float(np.sqrt(np.mean(x*x)))
def area(P,F):return norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]))*.5
def mid(P):return (P[:N]+P[N:2*N])*.5
def rigid(s,x,a,b):
 u,d,vh=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));R=u@vh
 if np.linalg.det(R)<0:u[:,-1]*=-1;R=u@vh
 return (s-a.mean(0))@R+b.mean(0)
def masks(m,faces,selected):
 P,F,O=join(list(m.values()));p=list(m).index(PANEL);s=np.flatnonzero(O==p);assert len(s)==len(selected)
 O[:]=0;O[s[selected]]=1;d={}
 for yaw in CAMERAS:
  valid,clay,wire,owners=render(P-np.array(CENTER),F,yaw,0,SPAN,SIZE,O)
  d[yaw]=(owners==1,clay,wire)
 return d
def broad(Ta,Tb):
 return ((Tb.max(1)>=Ta.min((0,1)))&(Tb.min(1)<=Ta.max((0,1)))).all(1)
def cross_selected(A,F,B,G,sa,sb):
 ta=A[F];tb=B[G];out=set()
 if sa is not None and sa.any():
  ok=broad(ta[sa],tb)
  if ok.any():
   aa=sa&broad(tb[ok],ta)
   if aa.any():out.update(tuple(map(int,x))for x in cross_exact(A,F,B,G,selected_a=aa,selected_b=ok))
 if sb is not None and sb.any():
  ok=broad(tb[sb],ta)
  if ok.any():
   bb=sb&broad(ta[ok],tb)
   if bb.any():out.update(tuple(map(int,x[::-1]))for x in cross_exact(B,G,A,F,selected_a=bb,selected_b=ok))
 return out
def contacts(m,physical,sel):
 non={};own={};parts=list(m)
 for n,s in sel.items():
  if not s.any():continue
  ix,inv,G=physical[n];X=m[n].points[ix];ids=exact(X,G,s)
  if len(ids):non[(n,n)]=set(tuple(map(int,p))for p in ids)
 for i,n in enumerate(parts):
  for j in range(i+1,len(parts)):
   k=parts[j]
   if n not in sel and k not in sel:continue
   sa=sel.get(n);sb=sel.get(k)
   if not ((sa is not None and sa.any()) or (sb is not None and sb.any())):continue
   aa=m[n];bb=m[k];ids=cross_selected(aa.points,aa.triangles,bb.points,bb.triangles,sa,sb)
   if ids:(own if n in OWNED and k in OWNED else non)[(n,k)]=ids
 return non,own
def count(x):return sum(len(v)for v in x.values())
def diff(a,b):
 keys=set(a)|set(b);return {k:b.get(k,set())-a.get(k,set())for k in keys if b.get(k,set())-a.get(k,set())}
def named(x):return {' | '.join(k):len(v)for k,v in sorted(x.items())}
def allrows(x):return {' | '.join(k):sorted([list(p)for p in v])for k,v in sorted(x.items())}
def main():
 start=time.monotonic()
 a=PosedGLB(SOURCE);b=PosedGLB(ROOT/'private-candidate.glb');init=np.load(ROOT/'private-initial.npz');midseq=np.load(ROOT/'private-sim-mid.npz');raw=np.load(ROOT/'private-sim-raw.npz');drv=np.load(ROOT/'private-driver.npz');Ffront=np.load(ROOT/'private-frontF.npy');E=midseq['edge'];ar=midseq['initial_edge_lengths'];M=midseq['mid'];m0=init['mid'];physical={};sel={};fixed={};F={};R0={};rmsA=[];rmsB=[];seamA=[];seamB=[];rows=[];pairs=[];images={};maxkey=0.;maxstatic=0.;allmask=[];soft=[];strain=[];aratio=[];attachment=[];hard=[];before=collections.Counter();after=collections.Counter()
 for i,k,n,p in a.surfaces():
  if n not in OWNED:continue
  P=a.array(p['attributes']['POSITION']);f=a.triangles(n,p);_,ix,inv=np.unique(np.round(P,7),axis=0,return_index=True,return_inverse=True);G=inv[f];physical[n]=(ix,inv,G);F[n]=f
  if n==PANEL:s=((init['raw_shell'][f]%N)//W<=16).all(1);fixed[n]=~init['lower_raw']
  else:s=init[n+'_affected'][f].any(1);fixed[n]=~init[n+'_affected']
  sel[n]=s
  if n!=PANEL:
   h=~fixed[n];tri=Ffront[init[n+'_face'][h]];r=np.einsum('vi,vij->vj',init[n+'_bary'][h],m0[tri]);R0[n]=norm(init[n+'_P'][h]-r)
 panelF=F[PANEL][sel[PANEL]];initialareas=area(init[PANEL+'_P'],panelF)
 assert sel[PANEL].sum()==2374 and np.min(initialareas)>0
 if (ROOT/'export-start.unix').exists():overall0=float((ROOT/'export-start.unix').read_text())
 else:overall0=time.time()
 for frame in frames:
  if time.time()-overall0>600:raise SystemExit('STOP combined export/eval wall cap')
  k=frame-FIRST;t=frame/30;pa={q.name:q for q in a.parts(clip=CLIP,time=t)};pb={q.name:q for q in b.parts(clip=CLIP,time=t)}
  assert len(pa)==len(pb)==215 and list(pa)==list(pb)
  r={'frame':frame,'time_s':t,'fresh_held':frame in HELD}
  for n in pa:
   assert np.array_equal(pa[n].triangles,pb[n].triangles)
   if n not in OWNED:assert np.array_equal(pa[n].points,pb[n].points)
   else:
    maxkey=max(maxkey,float(norm(pb[n].points-raw[n][k]).max())*1000)
    if fixed[n].any():maxstatic=max(maxstatic,float(norm(pb[n].points[fixed[n]]-pa[n].points[fixed[n]]).max())*1000)
    ix,inv,G=physical[n];seamA.extend(norm(pa[n].points-pa[n].points[ix[inv]])*1000);seamB.extend(norm(pb[n].points-pb[n].points[ix[inv]])*1000)
  ma=mid(pa[PANEL].points);mb=mid(pb[PANEL].points)
  anchor=ma[16*W:17*W];hard.extend(norm(mb[16*W:17*W]-anchor)*1000);soft.extend(norm(mb[14*W:16*W]-ma[14*W:16*W])*1000)
  current=norm(mb[E[:,0]]-mb[E[:,1]]);s=abs(current/ar-1);strain.extend(s)
  rr=area(pb[PANEL].points,panelF)/initialareas;aratio.extend(rr)
  attach=[]
  for n in TRIMS:
   h=~fixed[n];tr=Ffront[init[n+'_face'][h]];base=np.einsum('vi,vij->vj',init[n+'_bary'][h],mb[tr]);err=abs(norm(pb[n].points[h]-base)-R0[n])*1000;attach.extend(err)
  attachment.extend(attach)
  na,oa=contacts(pa,physical,sel);nb,ob=contacts(pb,physical,sel);nd=diff(na,nb);od=diff(oa,ob)
  rr=rigid(m0[:W],ma[:W],m0[16*W:17*W],anchor)
  if frame in HELD:
   rmsA.extend(norm(ma[:W]-rr));rmsB.extend(norm(mb[:W]-rr));before.update(named(na));after.update(named(nb))
  aa=masks(pa,F[PANEL],sel[PANEL]);bb=masks(pb,F[PANEL],sel[PANEL]);maskrows=[]
  for yaw in CAMERAS:
   m1,c1,w1=aa[yaw];m2,c2,w2=bb[yaw];q=int(m1.sum())>200;u=(m1|m2).sum();v=float((m1&m2).sum()/u)if u else None
   maskrows.append({'yaw':yaw,'source_visible_pixels':int(m1.sum()),'B_visible_pixels':int(m2.sum()),'qualified':bool(q),'IoU':v})
   if frame in HELD and q:allmask.append(v)
   if frame in BOARD_FRAMES:
    for name,cl,mask in (('A',c1,m1),('B',c2,m2)):
     im=np.repeat(cl[:,:,None],3,axis=2).astype(float);im[mask]=.45*im[mask]+.55*np.array([75,172,197]);images[frame,yaw,name]=Image.fromarray(np.uint8(im))
  r.update(nonbonded_A=count(na),nonbonded_B=count(nb),nonbonded_new=count(nd),owned_A=count(oa),owned_B=count(ob),owned_new=count(od),nonbonded_A_names=named(na),nonbonded_B_names=named(nb),nonbonded_new_names=named(nd),owned_new_names=named(od),actual_soft_mm=[rms(norm(mb[14*W:16*W]-ma[14*W:16*W])*1000),float(norm(mb[14*W:16*W]-ma[14*W:16*W]).max()*1000)],actual_edge_strain_p95_max=[float(np.percentile(s,95)),float(s.max())],actual_selected_min_area_ratio=float((area(pb[PANEL].points,panelF)/initialareas).min()),mask_rows=maskrows)
  rows.append(r);pairs.append({'frame':frame,'A_nonbonded':allrows(na),'B_nonbonded':allrows(nb),'new_nonbonded':allrows(nd),'A_owned':allrows(oa),'B_owned':allrows(ob),'new_owned':allrows(od)})
  print('actual held',frame,'nonbonded',count(na),count(nb),'new',count(nd),'owned',count(oa),count(ob),'IoU',[(v['yaw'],v['IoU'])for v in maskrows if v['qualified']],'seconds',time.monotonic()-start,flush=True)
  (ROOT/'evaluation-progress.json').write_text(json.dumps(rows,indent=2)+'\n')
 held=[r for r in rows if r['fresh_held']];cntA=sum(r['nonbonded_A']for r in held);cntB=sum(r['nonbonded_B']for r in held);motion=rms(np.array(rmsB))/rms(np.array(rmsA));settle=rms(norm(np.diff(M[-10:,:14*W],axis=0)*30));maskmin=min(allmask)if allmask else None;maskmean=float(np.mean(allmask))if allmask else None
 # Actual midpoint native playback at two predeclared intervals; true interpolation diagnostic, not retune.
 middle=[]
 for fr in (29,82):
  q={p.name:p for p in b.parts(only=OWNED,clip=CLIP,time=(fr+.5)/30)}
  er={n:float(norm(q[n].points-(raw[n][fr-FIRST]+raw[n][fr+1-FIRST])*.5).max()*1000)for n in OWNED};middle.append({'frame':fr+.5,'actual_vs_world_linear_mm':er})
 gates={'G1_native_exact':maxkey<=.05 and maxstatic<=.01,'G2_anchor_strain_area':max(hard)<=.01 and rms(np.array(soft))<=5 and max(soft)<=10 and np.percentile(strain,95)<=.05 and max(strain)<=.20 and min(aratio)>=.25,'G3_no_new_nonbonded':all(r['nonbonded_new']==0 and r['nonbonded_B']<=r['nonbonded_A']for r in rows),'G4_owned_trim':np.percentile(attachment,95)<=3 and max(attachment)<=10 and all(r['owned_B']<=r['owned_A']for r in held),'G5_reduction':cntA>0 and cntB<=.8*cntA and all(after[k]<=before[k]for k in set(before)|set(after)),'G6_motion_design':.65<=motion<=1.60 and maskmean is not None and maskmean>=.90 and maskmin>=.80 and all(sum(v['qualified']for v in r['mask_rows'])>=3 for r in held),'G7_settle_seams':settle<=.08 and max(seamB)<=max(seamA)+.01}
 result={'source_sha256':SOURCE_SHA,'candidate_sha256':sha(ROOT/'private-candidate.glb'),'actual_owners':215,'fresh_held_frames':HELD,'regression_frames':REST_CHECK,'actual_native_key_max_mm':maxkey,'actual_native_fixed_upper_max_mm':maxstatic,'hard_mm_max':max(hard),'soft_mm_RMS_max':[rms(np.array(soft)),max(soft)],'edge_absolute_strain_p95_max':[float(np.percentile(strain,95)),max(strain)],'min_actual_selected_area_ratio':min(aratio),'actual_source_relative_nonbonded_fresh_sum_A_B':[cntA,cntB],'named_fresh_A':dict(before),'named_fresh_B':dict(after),'new_nonbonded_fresh':sum(r['nonbonded_new']for r in held),'owned_fresh_A_B':[sum(r['owned_A']for r in held),sum(r['owned_B']for r in held)],'owned_fresh_new':sum(r['owned_new']for r in held),'attached_distance_change_mm_p95_max':[float(np.percentile(attachment,95)),max(attachment)],'motion_RMS_A_B_m':[rms(np.array(rmsA)),rms(np.array(rmsB))],'motion_ratio':motion,'held_qualified_mask_count':len(allmask),'held_mask_mean_min':[maskmean,maskmin],'last_0_30_s_velocity_RMS_m_s':settle,'actual_physical_duplicate_seam_max_mm_A_B':[max(seamA),max(seamB)],'native_halfway_diagnostics':middle,'gates_without_stock':{k:bool(v)for k,v in gates.items()},'frames':rows,'elapsed_s':time.monotonic()-start}
 # Convert NumPy scalar JSON safely.
 dump=lambda p,o:p.write_text(json.dumps(o,indent=2,default=lambda v:v.item())+'\n')
 dump(ROOT/'evaluation-result.json',result);dump(ROOT/'actual-contact-identity.json',pairs)
 size=260;gap=8;label=43;board=Image.new('RGB',(4*2*size+5*gap,4*(size+label)+gap),'white');dr=ImageDraw.Draw(board)
 for j,fr in enumerate(BOARD_FRAMES):
  for i,yaw in enumerate(CAMERAS):
   x=gap+i*(2*size+gap);y=gap+j*(size+label)
   dr.text((x,y),f'{fr/30:.3f}s | {yaw}° | native A / B',fill='black')
   for k,n in enumerate(('A','B')):board.paste(images[fr,yaw,n].resize((size,size)),(x+k*size,y+21))
 board.save(ROOT/'actual-native-geometry-board.jpg',quality=93)
 print(json.dumps({k:v for k,v in result.items()if k not in ('frames','native_halfway_diagnostics')},indent=2,default=lambda v:v.item()),flush=True)
if __name__=='__main__':main()
