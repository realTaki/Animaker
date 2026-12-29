"""Observation-only iterative comparison. Accesses only observed/id*/packet.json and masks, not evaluator-private source."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy import linalg
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa))
from render_views import Camera,raster
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
N=16;M=8;K=6;d=N*M*2;theta=np.arange(M)*2*np.pi/M
def ring_interp(j):
 q=j*(K-1)/(N-1);lo=min(K-2,int(q));a=q-lo;return lo,a
def maps():
 T=np.zeros((d,K*6));E=[]
 for i in range(N):
  lo,a=ring_interp(i)
  for j,t in enumerate(theta):
   r=(i*M+j)*2
   for k,w in [(lo,1-a),(lo+1,a)]:
    T[r,k*6:k*6+6]=T[r,k*6:k*6+6]+w*np.array([1,0,np.cos(t),0,np.sin(t),0])
    T[r+1,k*6:k*6+6]=T[r+1,k*6:k*6+6]+w*np.array([0,1,0,np.cos(t),0,np.sin(t)])
   for q in [(i,(j+1)%M)]+([(i+1,j)]if i+1<N else []):
    r2=(q[0]*M+q[1])*2
    for h in [0,1]:
     v=np.zeros(d);v[r+h]=1;v[r2+h]=-1;E.append(v)
 E=np.stack(E);R=.08*np.eye(d)+.25*(E.T@E)
 return T,R
T,R=maps()
def volume(P,F):
 z=P-P.mean(0);q=z[F];return float(np.einsum('ni,ni->n',q[:,0],np.cross(q[:,1],q[:,2])).sum()/6)
def areas_ring(P):
 x=P[:N*M].reshape(N,M,3)[:,:,[0,2]]
 return (x[:,:,0]*np.roll(x[:,:,1],-1,axis=1)-x[:,:,1]*np.roll(x[:,:,0],-1,axis=1)).sum(1)/2
def init(packet):
 r=packet['point_observations'];assert len(r)==N+2
 def mid(a):return (a[0]+a[1])/2
 point=[]
 for a in r[1:-1]:
  x,z=a['observed_intervals_mm'][:2];cx,cz=mid(x),mid(z);wx,wz=max(.25,(x[1]-x[0])/2),max(.25,(z[1]-z[0])/2)
  for t in theta:point.append([cx+wx*np.cos(t),a['relative_y_mm'],cz+wz*np.sin(t)])
 for a in [r[0],r[-1]]:
  x,z=a['observed_intervals_mm'][:2];point.append([mid(x),a['relative_y_mm'],mid(z)])
 P=np.asarray(point);F=[]
 for i in range(N-1):
  for j in range(M):
   a=i*M+j;b=i*M+(j+1)%M;c=(i+1)*M+j;dd=(i+1)*M+(j+1)%M
   F.extend([[a,b,c],[b,dd,c]])
 for j in range(M):
  a=j;b=(j+1)%M;c=(N-1)*M+j;dd=(N-1)*M+(j+1)%M;F.extend([[N*M,b,a],[N*M+1,c,dd]])
 F=np.asarray(F,int);assert len(P)==130 and len(F)==256
 if volume(P,F)<0:F=F[:,::-1].copy()
 # topology exact oriented opposite edges each two, no boundary
 E=np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2);se,inv,ct=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True);sign=np.where(E[:,0]<E[:,1],1,-1);assert np.all(ct==2)and np.all(np.bincount(inv,weights=sign)==0)and len(P)-len(se)+len(F)==2
 return P,F
def settings(packet):
 cams=[];right=[]
 for c in packet['camera']:
  cam=Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],size=(512,512));assert cam.describe()==c;cams.append(cam);right.append(cam.axes[0,[0,2]])
 dirs=np.asarray(right);desired=np.asarray([x['observed_intervals_mm']for x in packet['point_observations'][1:-1]])
 return cams,dirs,desired
def support(P,dirs,des):
 x=P[:N*M].reshape(N,M,3)[:,:,[0,2]]
 proj=np.einsum('nmi,ci->ncm',x,dirs);imin=proj.argmin(-1);imax=proj.argmax(-1)
 idx=np.stack([imin,imax],-1);value=np.stack([proj.min(-1),proj.max(-1)],-1);r=(des-value).ravel()
 D0=np.zeros((len(r),d));k=0
 for i in range(N):
  for c in range(len(dirs)):
   for j in [0,1]:
    u=(i*M+idx[i,c,j])*2;D0[k,u:u+2]=dirs[c];k+=1
 return r,D0,float(np.mean(r*r))
def actual_pts(base,q,T0):
 out=base.copy();out[:N*M,[0,2]]=base[:N*M,[0,2]]+(T0@q).reshape(-1,2);return out
def guard(P,F,P0):
 if not np.isfinite(P).all()or not np.array_equal(P[:,1],P0[:,1])or not np.array_equal(P[N*M:],P0[N*M:]):return {'ok':False,'reason':'nonfinite or protected y/caps modified'}
 area=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);ring=areas_ring(P);a0=areas_ring(P0);vol=volume(P,F)
 if area.min()<=1e-8 or vol<=0 or np.any(ring*a0<=1e-8):return {'ok':False,'reason':'degenerate, ring orientation or volume sign','min_triangle_doubled_area_mm2':float(area.min()),'volume_mm3':vol}
 pairs=len(exact(P/1000,F,np.ones(len(F),bool)));return {'ok':pairs==0,'strict_self':pairs,'volume_mm3':vol,'min_triangle_doubled_area_mm2':float(area.min()),'reason':'ok'if pairs==0 else 'strict own crossing'}
def boundary(mask):return mask&~binary_erosion(mask,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool),border_value=0)
def train_metrics(P,F,cams,targets):
 res=[]
 for c,m in zip(cams,targets):
  world=c.target+P/1000;h,_,_=raster(c(world),F,c.size,False);a=h>=0;U=np.count_nonzero(a|m);iou=float(np.count_nonzero(a&m)/max(U,1));ba=boundary(a);bm=boundary(m);z1=distance_transform_edt(~ba);z2=distance_transform_edt(~bm)
  dist=np.r_[z1[bm],z2[ba]]
  res.append({'yaw':c.yaw,'IoU':iou,'mean_boundary_px':float(dist.mean())if len(dist)else None})
 return res
def loadcase(k):
 p=D/'observed'/f'id{k}';packet=json.load(open(p/'packet.json'))
 for f,h in packet['mask_hashes'].items():assert sha(p/f)==h
 P0,F=init(packet);cams,dirs,des=settings(packet);targets=[np.asarray(Image.open(p/f'mask-{int(c.yaw)}.png'))>0 for c in cams];r,J,m=support(P0,dirs,des);qual={'id':k,'A_initial_rank':int(np.linalg.matrix_rank(J)),'B_initial_rank':int(np.linalg.matrix_rank(J@T)),'A_editable_num':d,'B_editable_num':T.shape[1],'initial_guard':guard(P0,F,P0),'initial_support_RMS_mm':float(np.sqrt(m)),'initial_train':train_metrics(P0,F,cams,targets),'common_initial_T':len(F),'common_initial_V':len(P0),'fit_packet_sha256':sha(p/'packet.json')}
 qual['pass']=qual['A_initial_rank']>=90 and qual['B_initial_rank']>=30 and qual['initial_guard']['ok']
 return packet,P0,F,cams,dirs,des,targets,qual
def prepare():
 out=D/'candidate-private';out.mkdir(exist_ok=True);rows=[]
 for k in [9,13]:
  packet,P0,F,cams,dirs,des,targets,q=loadcase(k);path=out/f'id{k}-initial.npz';np.savez_compressed(path,P0=P0,F=F);q['initial_P_I_sha256']=sha(path);rows.append(q)
 d0={'status':'PASS'if all(r['pass']for r in rows)else 'STOP','initial':rows};(D/'initial-qualification.json').write_text(json.dumps(d0,indent=2));print(json.dumps(d0,indent=2),flush=True)
def run():
 out=D/'candidate-private';initq=json.load(open(D/'initial-qualification.json'));assert initq['status']=='PASS'
 for k in [9,13]:
  packet,P0,F,cams,dirs,des,targets,q0=loadcase(k);b=np.load(out/f'id{k}-initial.npz');assert np.array_equal(P0,b['P0'])and np.array_equal(F,b['F']);assert sha(out/f'id{k}-initial.npz')==next(i['initial_P_I_sha256']for i in initq['initial']if i['id']==k)
  for name,T0 in [('A',np.eye(d)),('B',T)]:
   start=time.monotonic();qq=np.zeros(T0.shape[1]);cur=P0.copy();r,j,ms=support(cur,dirs,des);trust=6.;gf=guard(cur,F,P0);assert gf['ok'];state=[cur.copy()];params=[qq.copy()];props=[];p0=[];rows=[];srows=[{'round':0,'support_RMS_mm':float(np.sqrt(ms)),'train_metrics':train_metrics(cur,F,cams,targets),'guard':gf,'selected_state_exact_sha256':hashlib.sha256(cur.tobytes()).hexdigest()}];TR=T0.T@R@T0
   for it in range(1,13):
    ts=time.monotonic();r,J,current=support(cur,dirs,des);jj=J@T0;H=jj.T@jj+TR;v=jj.T@r;delta=linalg.solve(H,v,assume_a='pos',check_finite=True);corr=(T0@delta).reshape(-1,2);move=float(np.max(np.linalg.norm(corr,axis=1)));scale=min(1.,trust/max(move,1e-30));proposal_q=qq+delta*scale;P=actual_pts(P0,proposal_q,T0);pr,jp,mc=support(P,dirs,des);g=guard(P,F,P0);rr=train_metrics(P,F,cams,targets);ok=g['ok'] and current-mc>1e-10;why='accepted'if ok else ('physical guard:'+g['reason']if not g['ok'] else 'no strict residual decrease');before=trust
    if ok:cur=P;qq=proposal_q;trust=min(6.,trust*1.25);ss=rr;sg=g
    else:trust*=.5;ss=srows[-1]['train_metrics'];sg=srows[-1]['guard']
    sel=support(cur,dirs,des)[2];props.append(P.copy());p0.append(proposal_q.copy());state.append(cur.copy());params.append(qq.copy());elapsed=time.monotonic()-ts
    rows.append({'round':it,'current_RMS_mm':float(np.sqrt(current)),'proposal_RMS_mm':float(np.sqrt(mc)),'accepted':bool(ok),'reason':why,'selected_RMS_mm':float(np.sqrt(sel)),'proposal_point_step_max_mm':move*scale,'active_support_rank':int(np.linalg.matrix_rank(jj)),'regularized_normal_condition':float(np.linalg.cond(H)),'trust_before_mm':before,'trust_after_mm':trust,'proposal_guard':g,'proposal_train_metrics':rr,'actual_round_seconds':elapsed,'proposal_P_exact_sha256':hashlib.sha256(P.tobytes()).hexdigest(),'selected_state_exact_sha256':hashlib.sha256(cur.tobytes()).hexdigest()})
    srows.append({'round':it,'support_RMS_mm':float(np.sqrt(sel)),'train_metrics':ss,'guard':sg,'selected_state_exact_sha256':rows[-1]['selected_state_exact_sha256']})
    print(k,name,it,why,'RMS',rows[-1]['selected_RMS_mm'],'step_ms',elapsed*1000,flush=True)
   f=out/f'id{k}-{name}-states.npz';np.savez_compressed(f,selected_states=np.stack(state),selected_parameters=np.stack(params),proposed_states=np.stack(props),proposed_parameters=np.stack(p0),F=F);rec={'target':k,'arm':name,'editable_parameters':T0.shape[1],'proposals':rows,'selected_states':srows,'proposal_count':len(rows),'accepted_count':sum(r['accepted']for r in rows),'iteration_wall_seconds':time.monotonic()-start,'state_sha256':sha(f),'common_initial_P_I_sha256':q0.get('initial_P_I_sha256',sha(out/f'id{k}-initial.npz'))};(out/f'id{k}-{name}-receipt.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:assert sys.argv[1]=='run';run()
