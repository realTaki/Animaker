"""Q9/e24 matched observed-only periodic section family; one optional fixed actual clearance constraint set."""
import numpy as np,json,time,hashlib
from pathlib import Path
from scipy.optimize import minimize,LinearConstraint,Bounds
from native_rig import DEV,matrices,blended,deform
D=Path(__file__).resolve().parent
N=18;H=4
def family(a):
 u,v=a['chart'].T
 # Uniform periodic cubic cardinal B-spline; local four basis weights.
 q=(u%1)*N;i=np.floor(q).astype(int);t=q-i;w=np.stack(((1-t)**3/6,(3*t**3-6*t*t+4)/6,(-3*t**3+3*t*t+3*t+1)/6,t**3/6),axis=1)
 U=np.zeros((len(u),N));np.put_along_axis(U,(i[:,None]+np.arange(-1,3))%N,w,axis=1)
 V=np.stack(((1-v)**3,3*(1-v)**2*v,3*(1-v)*v*v,v**3),axis=1)*((4*v*(1-v))[:,None]);B=np.einsum('vi,vj->vij',U,V).reshape(len(v),N*H)
 def interp(x,p):return np.stack([np.interp(u%1,x,p[:,k])for k in range(3)],axis=1)
 Top=interp(a['topU'],a['topP']);Hem=interp(a['hemU'],a['hemP']);P0=Top*(1-v[:,None])+Hem*v[:,None]
 for n in ('top','hem'):
  for j,p in zip(a[n+'I'],a[n+'P']):P0[j]=p;B[j]=0
 return P0,B
def matrices_objective(a,P0,B):
 # mm coefficients in C-order angular×axial×xyz; same A/B objective.
 id=np.arange(N*H).reshape(N,H);R=[]
 for i in range(N):
  for j in range(H):
   r=np.zeros(N*H);r[id[(i-1)%N,j]]=1;r[id[i,j]]=-2;r[id[(i+1)%N,j]]=1;R.append(.10*r)
 for i in range(N):
  for j in range(1,H-1):
   r=np.zeros(N*H);r[id[i,j-1]]=1;r[id[i,j]]=-2;r[id[i,j+1]]=1;R.append(.15*r)
 R.extend(.03*np.eye(N*H))
 X=np.vstack((B[a['marks']],np.array(R)));Y=np.vstack(((a['mark_pos']-P0[a['marks']])*1000,np.zeros((len(R),3))))
 return X,Y
def outer_hits(T,origin,direction):
 # Exact ray/triangle positive intersection. No capsule or source skirt reference.
 e1=T[:,1]-T[:,0];e2=T[:,2]-T[:,0];h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h);valid=np.abs(det)>1e-12
 inv=np.divide(1.,det,out=np.zeros_like(det),where=valid);s=origin-T[:,0];u=inv*np.einsum('ij,ij->i',s,h);q=np.cross(s,e1);v=inv*np.einsum('ij,j->i',q,direction);t=inv*np.einsum('ij,ij->i',e2,q)
 ok=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>=0)
 return float(t[ok].max())if ok.any()else None
def clearance(a,P,B):
 F=a['Skirt_F'];hip=a['bind'][a['bones'].tolist().index('Hips'),:3,3];rows=[];rhs=[];receipt={}
 for pose,ops in DEV.items():
  M=matrices(a,ops);S=blended(a,'Skirt',M);v=np.einsum('vab,vb->va',S[:,:3,:3],P)+S[:,:3,3];locations=np.vstack((v,v[F].mean(1)))
  T=np.vstack([deform(a,n,M)[a[n+'_F']]for n in ('SiroinoSotai_PC','Panties','Socks')]);lo=T[:,:,1].min(1);hi=T[:,:,1].max(1)
  # Exact local linear clearance rows in the authored rest coefficient frame.
  counts={'samples':len(locations),'ray_hits':0,'near_lt8mm':0,'violations_lt1mm':0,'immutable_near':0,'immutable_violations':0,'row_count':0,'min_gap_mm':None,'min_mutable_gap_mm':None}
  for j,p in enumerate(locations):
   o=np.array([hip[0],p[1],hip[2]]);r=p-o;rad=np.linalg.norm(r)
   if rad<1e-9:continue
   d=r/rad;sel=(lo<=p[1]+1e-10)&(hi>=p[1]-1e-10);hit=outer_hits(T[sel],o,d)if sel.any()else None
   if hit is None:continue
   gap=(rad-hit)*1000;counts['ray_hits']+=1
   counts['min_gap_mm']=gap if counts['min_gap_mm'] is None else min(counts['min_gap_mm'],gap)
   if gap>=8.:continue
   counts['near_lt8mm']+=1;counts['violations_lt1mm']+=int(gap<1.)
   ix=np.array([j])if j<len(v)else F[j-len(v)]
   # derivative of millimetre sample position along posed direction w.r.t. millimetre control vectors.
   k=np.einsum('i,vij->vj',d,S[ix,:3,:3]);row=np.einsum('vi,vj->ij',B[ix],k).ravel()/len(ix)
   if np.linalg.norm(row)<1e-10:
    counts['immutable_near']+=1;counts['immutable_violations']+=int(gap<1.);continue
   counts['min_mutable_gap_mm']=gap if counts['min_mutable_gap_mm'] is None else min(counts['min_mutable_gap_mm'],gap)
   rows.append(row);rhs.append(1.-gap);counts['row_count']+=1
  receipt[pose]=counts
 return np.asarray(rows).reshape(-1,N*H*3),np.asarray(rhs),receipt
def main():
 a=np.load(D/'private-fit-context.npz');assert 'Skirt_P'not in a.files and 'Skirt_N'not in a.files
 P0,B=family(a);X,Y=matrices_objective(a,P0,B);t0=time.perf_counter();ca=np.linalg.lstsq(X,Y,rcond=None)[0];elapsed_a=time.perf_counter()-t0;A=P0+B@ca/1000
 np.savez_compressed(D/'private-A.npz',P=A,coeff_mm=ca)
 clock=time.perf_counter();C,R,cr=clearance(a,A,B);constraint_s=time.perf_counter()-clock
 # Fixed exact quadratic objective in incremental parameters. No changes to constraint supports or objective after A.
 L=np.kron(X,np.eye(3));rr=(X@ca-Y).ravel();Hess=L.T@L;g=L.T@rr
 def f(z):return float(z@Hess@z+2*g@z)
 def grad(z):return 2*(Hess@z+g)
 t0=time.perf_counter();z0=np.zeros(ca.size)
 if len(C):
  bs=minimize(f,z0,jac=grad,method='SLSQP',bounds=Bounds(-15*np.ones(ca.size),15*np.ones(ca.size)),constraints=[LinearConstraint(C,R,np.inf)],options={'ftol':1e-9,'maxiter':500,'disp':False})
  z=bs.x;err=float(np.max(np.maximum(R-C@z,0)));passed=bool(bs.success and err<=.01);solver={'success':bool(bs.success),'status':int(bs.status),'message':str(bs.message),'iterations':int(bs.nit),'max_constraint_shortfall_mm':err}
 else:z=z0;passed=True;solver={'success':True,'status':0,'message':'No active near-body clearance rows; unchanged A','iterations':0,'max_constraint_shortfall_mm':0.}
 elapsed_b=time.perf_counter()-t0;cb=ca+z.reshape(ca.shape);Bs=P0+B@cb/1000
 def stats(p,c):
  e=p[a['marks']]-a['mark_pos'];return {'marker_RMS_mm':float(np.sqrt(np.mean(np.sum(e*e,axis=1)))*1000),'max_marker_mm':float(np.linalg.norm(e,axis=1).max()*1000),'objective':float(np.sum((X@c-Y)**2))}
 rep={'A':stats(A,ca),'B_solver':solver,'development_constraint_support':cr,'constraint_rows':len(C),'constraint_violating_at_A':int((R>0).sum()),'seconds':{'A_least_squares':elapsed_a,'construct_actual_native_clearance':constraint_s,'B_solver':elapsed_b},'B_qualified':passed,'B_max_scalar_change_mm':float(np.abs(z).max()),'B_max_P_change_mm':float(np.linalg.norm(Bs-A,axis=1).max()*1000)}
 if passed:
  rep['B']=stats(Bs,cb);np.savez_compressed(D/'private-B.npz',P=Bs,coeff_mm=cb)
 np.savez_compressed(D/'private-clearance-witness.npz',C=C,R=R,delta_mm=z)
 (D/'fit-receipt.json').write_text(json.dumps(rep,indent=2,allow_nan=False)+'\n');print(json.dumps(rep,indent=2),flush=True)
 if not passed:raise SystemExit('Pre-export B physical linear clearance qualification fail, no B candidate or held evaluation')
if __name__=='__main__':main()
