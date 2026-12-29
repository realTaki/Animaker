"""Source-neutral shoulder domain and matched spatial/owner weighted 4-control profile."""
from native_body import *
from collections import defaultdict
# These physical coordinates and original source region were fixed by neutral-only PHX scout.
STATIONS=(.095,.115,.135,.155)
TRAIN=((0,0),(0,90))
HELD=((-35,25),(35,25),(65,15),(115,25),(180,0))
N=768;CENTER=(.115,1.115,.008);SPAN=.245
D0=SPAN/N
COEFF_LO=np.array([-25.,-0.5,-25.,-0.5]);COEFF_HI=-COEFF_LO # offsets mm, dimensionless affine scales
def cam(k):return Camera(CENTER,SPAN,*k,(N,N))
def smooth(v):
 v=np.clip(v,0.,1.);return v*v*(3-2*v)
def domains(g):
 P,F=g['P'],g['T'];x,y,z=P.T
 loc=(x>.035)&(x<.185)&(y>1.044)&(y<1.177)
 core=loc&(x>=.085)&(x<=.145)&(y>=1.075)&(y<=1.161)
 obs=(x>0)&(x<.235)&(y>1.04)&(y<1.182)
 os=obs[F].any(1)&(x[F].min(1)>0)
 assert (loc.sum(),core.sum(),loc[F].any(1).sum(),core[F].any(1).sum(),os.sum())==(458,92,992,220,1303)
 return loc,core,os
def duplicate_sets(P):
 u,ids,ct=np.unique(P,axis=0,return_inverse=True,return_counts=True)
 return [np.flatnonzero(ids==i)for i in np.flatnonzero(ct>1)]
def fields(g):
 P=g['P'];x,y,z=P.T;loc,core,os=domains(g)
 a=smooth((x-.035)/(.085-.035))*smooth((.185-x)/(.185-.145))*smooth((y-1.044)/(1.075-1.044))*smooth((1.177-y)/(1.177-1.161))
 a[~loc]=0
 W=g['nativeWeights'];v=np.stack(list(W.values()));r=W['Shoulder_L']+W['UpperArm_L']+W['UpperArm_Twist_L'];s=v.sum(0)
 owner=np.clip(np.divide(r,s,out=np.zeros_like(r),where=s>0),0,1)
 gs=duplicate_sets(P)
 for k in gs:owner[k]=np.mean(owner[k])
 # Explicit floor: retain smooth displacement capability at shoulder/chest transition rather than hard-lock zero-owner rows.
 b=a*(.20+.80*owner)
 return a,b,owner,gs
def position(g,k,c):
 P=g['P'];A,B,_,_=fields(g);s=A if k=='A'else B;d=np.zeros_like(P)
 d[:,1]=s*(c[0]*.001+c[1]*(P[:,1]-CENTER[1]))
 d[:,2]=s*(c[2]*.001+c[3]*(P[:,2]-CENTER[2]))
 v=P+d
 assert np.array_equal(v[:,0],P[:,0])and np.array_equal(v[~domains(g)[0]],P[~domains(g)[0]])
 return v
def obs_mask(g,v,k):
 _,_,ob=domains(g);C=cam(k);T=g['T'][ob];h,b,d=raster(C(v),T,C.size,one_sided=False)
 return h>=0,h,d
def observe(front,top):
 a=[];rows=[]
 for x in STATIONS:
  i=int(round(N/2+(x-CENTER[0])/D0-.5));xp=CENTER[0]+(i+.5-N/2)*D0;me=[]
  for m,k in [(front,'front'),(top,'top')]:
   v=np.flatnonzero(m[:,i]);assert len(v)>=40 and v[0]>2 and v[-1]<N-3 and np.all(np.diff(v)==1), (x,k,len(v),'clipped/fragmented')
   me.append(v)
  # Front lower silhouette is an artificial source-isolation cut, deliberately not fitted.
  y=CENTER[1]-(me[0][0]+.5-N/2)*D0
  # At pitch90, image up=-Z, therefore image row increases with Z.
  zs=CENTER[2]+(me[1][[0,-1]]+.5-N/2)*D0
  a.append([y,*zs]);rows.append({'nominalX_M':x,'actualPixelColumn':i,'actualX_M':float(xp),'actualFrontSupportPx':[int(me[0][0]),int(me[0][-1])],'actualTopSupportPx':[int(me[1][0]),int(me[1][-1])]})
 return {'actualObservedValuesM':np.asarray(a).tolist(),'actualRows':rows}
def x_sections(g,rows):
 P=g['P'];_,_,ob=domains(g);F=g['T'][ob];edge=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);edge=np.unique(np.sort(edge,axis=1),axis=0)
 out=[]
 for r in rows:
  q=r['actualX_M'];x=P[edge,0];ii=(x[:,0]-q)*(x[:,1]-q)<=0;ii&=(x[:,0]!=x[:,1]);e=edge[ii];xx=P[e,0];t=(q-xx[:,0])/(xx[:,1]-xx[:,0]);assert len(e)>=8 and np.all((t>=0)&(t<=1))
  out.append((e,t))
 return out
def predict(P,sections):
 out=[]
 for i,t in sections:
  q=P[i[:,0]]*(1-t[:,None])+P[i[:,1]]*t[:,None];out.append([q[:,1].max(),q[:,2].min(),q[:,2].max()])
 return np.asarray(out)
