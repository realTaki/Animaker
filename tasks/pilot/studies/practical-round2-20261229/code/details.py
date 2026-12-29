"""Low source-shaped boot sole after actual legacy CSG returned empty both soles/heels.
No weapon mesh; a simple nonfunctional role-design dark hip utility pouch."""
from pathlib import Path
import numpy as np,json
from scipy.interpolate import PchipInterpolator
D=Path(__file__).parent
plan=np.array([[.0684,.1455],[.0840,.1424],[.0985,.1330],[.1090,.1170],[.1142,.0950],[.1144,.0700],[.1112,.0450],[.1076,.0200],[.1052,-.0050],[.1030,-.0300],[.0968,-.0500],[.0835,-.0625],[.0650,-.0660],[.0465,-.0625],[.0332,-.0500],[.0270,-.0300],[.0254,-.0050],[.0238,.0200],[.0230,.0450],[.0236,.0700],[.0285,.0950],[.0385,.1170],[.0530,.1424]])
seat=np.array([[-.070,.046],[-.045,.044],[-.020,.041],[.008,.0365],[.030,.0285],[.055,.0215],[.085,.019],[.112,.020],[.132,.0232],[.150,.030]])
fn=PchipInterpolator(seat[:,0],seat[:,1]);meshes=[]
def mesh(name,rows,joints,weight,c):
 n=len(rows[0]);P=np.vstack(rows);F=[]
 for j in range(len(rows)-1):
  for i in range(n):
   a=j*n+i;b=j*n+(i+1)%n;c0=a+n;d=b+n;F.extend([[a,b,c0],[b,d,c0]])
 P=np.vstack([P,rows[0].mean(0),rows[-1].mean(0)]);i0=len(P)-2;i1=len(P)-1
 for i in range(n):j=(i+1)%n;F.extend([[i0,j,i],[i1,(len(rows)-1)*n+i,(len(rows)-1)*n+j]])
 F=np.array(F);vol=np.einsum('ij,ij->',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]]))/6
 if vol<0:F=F[:,::-1]
 N=np.zeros_like(P);cross=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
 for i in range(3):np.add.at(N,F[:,i],cross)
 N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-12)
 u=np.c_[(np.arctan2(P[:,0],P[:,2])+np.pi)/(2*np.pi),(P[:,1]-P[:,1].min())/max(np.ptp(P[:,1]),.001)]
 meshes.append(dict(name=name,P=P.tolist(),N=N.tolist(),UV=u.tolist(),I=F.tolist(),C=np.tile(c,(len(P),1)).tolist(),jointNames=joints,JW=weight(P).tolist(),morph={},material='BodyMat'))
for s,tag in [(1,'l'),(-1,'r')]:
 center=plan.mean(0);rows=[]
 for r,h in [(0.94,0),(1.,.20),(1.,.78),(.92,1)]:
  xz=center+(plan-center)*r;z=xz[:,1];top=fn(np.clip(z,seat[0,0],seat[-1,0]));bottom=.005+.009*np.clip((z-.11)/.04,0,1)
  y=bottom+(top-bottom)*h;rows.append(np.c_[s*xz[:,0],y,z])
 def wt(P):
  t=np.clip((P[:,2]-.052)/(.108-.052),0,1);t=t*t*(3-2*t);return np.c_[1-t,t]
 mesh('Boot sole · source plan '+tag,rows,['foot_'+tag,'ball_'+tag],wt,[.030,.034,.043])
# decorative hip utility pouch, approximate source-based dark form (not weapon or functional hardware)
n=8;theta=np.arange(n)*2*np.pi/n;rows=[]
for y,xw,zw in [(.704,.013,.022),(.727,.020,.026),(.827,.021,.027),(.85,.015,.021)]:
 rows.append(np.c_[.145+xw*np.cos(theta),np.full(n,y),.010+zw*np.sin(theta)])
mesh('Decorative hip utility pouch',rows,['thigh_l'],lambda P:np.ones((len(P),1)),[.031,.034,.044])
(D/'stage/details.json').write_text(json.dumps({'meshes':meshes,'source':'Pilot native recorded sole plan/seat; source design cosmetic pouch only'}))
