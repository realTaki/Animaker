"""Open fixed-Y thin ribbon: four cubic controls per scalar, no end caps or unknown thickness."""
import numpy as np
Y0=.14;Y1=.25;ROWS=17;COLS=5
def basis(t):
 t=np.asarray(t);s=1-t
 return np.stack([s**3,3*t*s*s,3*t*t*s,t**3],axis=-1)
def evaluate(q,t,u):
 q=np.asarray(q,float);b=basis(t);v=b@q.reshape(5,4).T
 x,z,w,phi,cam=v.T;y=Y0+(Y1-Y0)*np.asarray(t);a=np.deg2rad(phi)
 c=np.c_[x/1000,y,z/1000];e=np.c_[np.cos(a),np.zeros(len(a)),np.sin(a)];n=np.c_[-np.sin(a),np.zeros(len(a)),np.cos(a)]
 u=np.asarray(u);p=c[:,None,:]+(w/1000)[:,None,None]*u[None,:,None]*e[:,None,:]+(cam/1000)[:,None,None]*(1-u[None,:,None]**2)*n[:,None,:]
 return p,c,e,w,cam
def geometry(q):
 p,*_=evaluate(q,np.linspace(0,1,ROWS),np.linspace(-1,1,COLS));f=[]
 for i in range(ROWS-1):
  for j in range(COLS-1):
   a=i*COLS+j;f.extend([[a,a+1,a+COLS+1],[a,a+COLS+1,a+COLS]])
 return p.reshape(-1,3),np.asarray(f,np.int32)
def init(center):
 t=(center[:,1]-Y0)/(Y1-Y0);xz=np.linalg.lstsq(basis(t),center[:,[0,2]]*1000,rcond=None)[0].T
 return np.r_[xz.ravel(),np.full(4,3.),np.zeros(8)]
def bounds(q):
 return np.r_[q[:8]-8,np.full(4,.7),np.full(4,-89),np.full(4,-3.5)],np.r_[q[:8]+8,np.full(4,9.),np.full(4,89),np.full(4,3.5)]
