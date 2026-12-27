"""Bounded single selected-lock0 centerline ablation, exact old formal geometry.
C2 smooth support over distal body, no new triangles or per-view shape.
Source with-hair dark local body is a weak observed occupancy constraint,
not a claim of exact strand identity. All non-selected solids unchanged.
"""
import json,sys,numpy as np
from pathlib import Path
from collections import Counter
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt,map_coordinates
from PIL import Image
sys.path.insert(0,__import__('os').environ['ANIMAKER_QA_DIR']);from strict_crossing_gate import exact
D=Path(__import__('os').environ['MANJU_E3_WORKDIR']);B=D/'rear85-final-audit';A=json.load(open(B/'mesh-audit-input.json'));H=json.load(open(B/'head-geometry.json'));G=json.load(open(B/'garment-geometry.json'));names=A['names']+['HEAD']+[g['name']for g in G];P=[np.asarray(x,np.float32).astype(float)for x in A['P']]+[np.asarray(H['vertices'],np.float32).astype(float)]+[np.asarray(g['P'],np.float32).astype(float)for g in G];F=[np.asarray(x)for x in A['F']]+[np.asarray(H['faces'])]+[np.asarray(g['F'])for g in G];labels=np.repeat(np.arange(len(F)),[len(f)for f in F]);loc=np.concatenate([np.arange(len(f))for f in F]);off=np.cumsum([0]+[len(v)for v in P]);allF=np.concatenate([f+off[i]for i,f in enumerate(F)])
def pairs(V):
 q=exact(np.concatenate(V),allF,labels==45);return {(int(i),int(loc[a]),int(j),int(loc[b]))for(a,b),(i,j)in zip(q,labels[q])}
base=pairs(P);old=P[45];assert len(old)==446;V=old[:444].reshape(37,12,3);center=V.mean(1);J=np.arange(37);start,end=19,34
t=np.clip((J-start)/(end-start),0,1);knots=np.r_[np.zeros(4),[.2,.4,.6,.8],np.ones(4)];W=BSpline.design_matrix(t,knots,3,extrapolate=False).toarray()[:,2:-2];W[(J<=start)|(J>=end)]=0
def moved_params(x):
 dd=W@x.reshape(4,2);c=center.copy();c[:,[0,2]]+=dd
 return c
def turn(c):
 d=np.diff(c,axis=0);u=d/np.linalg.norm(d,axis=1)[:,None];T=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)));return u,T
C=json.load(open(D/'hair-coverage34/hair-cameras.json'));cams={q['frame']:q for q in C['fit']+C['holdout']};pp=C['common_pose'];r,pi=np.deg2rad([pp['roll_deg'],pp['pitch_deg']]);R=(np.array([[np.cos(r),-np.sin(r),0],[np.sin(r),np.cos(r),0],[0,0,1]])@np.array([[1,0,0],[0,np.cos(pi),-np.sin(pi)],[0,np.sin(pi),np.cos(pi)]]))*pp['scale'];pal=json.load(open(D/'long-lock-shape84b-probe/palette.json'))
def project(c,q):
 a=np.deg2rad(q['yaw_deg']);M=np.array([[np.cos(a),0,-np.sin(a)],[0,1,0]])@R
 return ((c-[0,.5,0])@M.T+q['offset']+[0,.42])*[208,-208]+260
rows=[]
for f in [60,192,204,198]:
 q=cams[f];src=np.array(Image.open(D/f'long-lock-shape84b-probe/raw-{f}.png').convert('RGB')).astype(int);r,g,b=src.transpose(2,0,1);m=(r<150)&(g<135)&(b<158)&(r-g>=2)&(b-r<20);m[:245]=False;m[:,:280]=False;m[:,460:]=False
 dist=distance_transform_edt(~m);actual=np.array(Image.open(D/f'rear85-side-study/new-id-{f}.png').convert('RGB'));sel=np.all(actual==pal[45]['rgb'],axis=-1);near=distance_transform_edt(~sel);xy=project(center,q);jj=np.arange(start+1,end);p=xy[jj][...,::-1].T;vis=map_coordinates(near,p,order=1,mode='constant',cval=1e3)<3.;jj=jj[vis];rows.append(dict(frame=f,q=q,split=q['split'],dist=dist,j=jj))
def obs(c,row):
 xy=project(c,row['q'])[row['j']];return map_coordinates(row['dist'],xy[:,::-1].T,order=1,mode='constant',cval=1000)
def obj(x):
 c=moved_params(x);u,T=turn(c);v=u[1:]-u[:-1]
 # Smooth the actual turn, keep close to previous centerline, and require
 # projected visible lock center within a source dark hair region where seen.
 # Only designated fit views; held observation not used in solve.
 return np.r_[v[start-2:end].ravel()*4.,x/.035*.45,*[obs(c,row)*.18 for row in rows if row['split']=='fit']]
fit=least_squares(obj,np.zeros(8),bounds=(-.045,.045),loss='soft_l1',f_scale=1.,max_nfev=35);target=moved_params(fit.x)
def propose(alpha):
 c=center+(target-center)*alpha;q=old.copy();q[:444]=(V+(c-center)[:,None,:]).reshape(-1,3);q=q.astype(np.float32).astype(float)
 return q,c
def local_gate(q):
 f=F[45];u=np.cross(old[f[:,1]]-old[f[:,0]],old[f[:,2]]-old[f[:,0]]);v=np.cross(q[f[:,1]]-q[f[:,0]],q[f[:,2]]-q[f[:,0]]);area=np.linalg.norm(v,axis=1);md=float(np.min(np.sum(u*v,axis=1)/(np.linalg.norm(u,axis=1)*area)));return md,float(area.min()/2)
attempt=[];best=None
for alpha in [1,.5,.25,.125]:
 q,c=propose(alpha);cur=P.copy();cur[45]=q;new=pairs(cur);n=new-base;gone=base-new
 selfCount=sum(i==j for i,x,j,y in new);newHeadCloth=sum(i>=73 or j>=73 for i,x,j,y in new);minDot,area=local_gate(q);u,tt=turn(c);record=dict(alpha=alpha,changed=int(np.any(q!=old,axis=1).sum()),maxMove=float(np.linalg.norm(q-old,axis=1).max()),maxTurn=float(tt[start-2:end].max()),newPairCount=len(n),removedPairCount=len(gone),before=len(base),after=len(new),selfCount=selfCount,headCloth=newHeadCloth,minDot=minDot,minArea=area,newPartners=dict(Counter(names[j if i==45 else i] for i,x,j,y in n)),observations=[dict(frame=r['frame'],split=r['split'],visibleRows=len(r['j']),before=float(np.mean(obs(center,r)))if len(r['j'])else None,after=float(np.mean(obs(c,r)))if len(r['j'])else None)for r in rows]);attempt.append(record);print(record,flush=True)
 safe=(not selfCount and not newHeadCloth and not len(n) and minDot>.5)
 # One continuous proposal, bounded backtracking only for strict safety;
 # retain exact rejected full-amplitude evidence if none satisfies all gates.
 if best is None:best=(q,c,record)
 if safe:best=(q,c,record);break
q,c,r=best;u,oldTurn=turn(center);v,newTurn=turn(c);out=dict(scope='single fixed smooth B-spline displacement over actually existing 37-section lock0; all cross-section offsets and other solids fixed; source visible dark occupancy only not identity; strict backtrack no new exact pairs for promotion',beforeReceipt='R85 actual ordinary P/I exact',control=fit.x.tolist(),oldTurn=oldTurn.tolist(),newTurn=newTurn.tolist(),oldCenter=center.tolist(),newCenter=c.tolist(),attempts=attempt,selected=r,safe=not(r['selfCount']or r['headCloth']or r['newPairCount'])and r['minDot']>.5,positions=q.tolist())
json.dump(out,open(D/'hair-lock0-continuous-ablation.json','w'),indent=1)
json.dump({'count':len(base),'pairs':sorted(base)},open(D/'hair-lock0-contact-baseline.json','w'))
