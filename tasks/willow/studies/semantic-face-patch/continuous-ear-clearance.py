#!/usr/bin/env python3
"""Single actual physical front/back ear clearance repair of the failed C
relief proposal. Freeze all C-side-chart positions (Y/Z), roots/back/outer,
indices and material. Every true projected front/back triangle overlap corner
is a linear depth inequality; a shared low-order smooth relief field fixes
both ears, not a per-vertex clamp. Exact strict crossing gate follows.
"""
import os
from pathlib import Path
import ast,struct,json,copy,hashlib,sys,numpy as np
from collections import defaultdict
from scipy.optimize import linprog,minimize,LinearConstraint
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ.get('ANIMAKE_WILLOW_STUDY_DIR',str(BASE/'dist/face-semantic-study')));sys.path.insert(0,str(BASE/'base/qa'))
from strict_crossing_gate import exact
from planar_surface_cut import clip,ccwpoly,area
S=.414/350;oldstem='continuous-broad-orbit-full';src='continuous-ear-relief';stem='continuous-ear-clearance'
old=json.loads((D/(oldstem+'-mesh.json')).read_text());p=json.loads((D/(src+'-mesh.json')).read_text());out=copy.deepcopy(p)
tree=ast.parse(Path(__file__).with_name('continuous-jaw-meridians.py').read_text())
for name in ('norm','weld','edges','facet','parse'):
 v=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name==name);exec(compile(ast.Module(body=[v],type_ignores=[]),'<existing exact geometry helpers>','exec'),globals())
C=np.array([-7.,209.]);allB=[];allR=[];allM=[];info=[];sideInfo=[]
# Shared low-order field: global center, radial mid, two angular harmonics
# and their attenuated interior analogues. Continuous zero at outer seam;
# angle-weighted terms vanish at center. Values in pixel equivalents.
for k,side in [(7,1),(8,-1)]:
 P=np.asarray(p[k]['P'],np.float32).astype(float);P0=np.asarray(old[k]['P'],np.float32).astype(float);F=np.asarray(p[k]['F'],int)
 xy=np.c_[P[:,2]/S,175-(P[:,1]-1.615)/S];x=side*P[:,0]/S;n=36;d=xy[2*n:3*n]-C
 a=np.arctan2(d[:,1]/20,d[:,0]/12);w=np.c_[np.cos(a),np.sin(a),np.cos(2*a),np.sin(2*a)]
 B=np.zeros((len(P),10))
 for j,r in enumerate([.86,.70,.49],3):
  row=slice(j*n,(j+1)*n);mid=4*r*(1-r);B[row,0]=(1-r)**2;B[row,1]=mid;B[row,2:6]=mid*w;B[row,6:10]=mid*(1-r)*w
 B[-1,0]=1
 rootpoly=xy[2*n:3*n];a0=rootpoly;b0=np.roll(rootpoly,-1,axis=0);d0=b0-a0
 def dist(q):
  t=np.clip(((q-a0)*d0).sum(1)/(d0*d0).sum(1),0,1);return np.linalg.norm(q-a0-t[:,None]*d0,axis=1).min()
 # All actual overlapping triangles from backside strips 0→1→2 and
 # front-side disk 2→...→center. Both share only the actual outer boundary.
 T=xy[F];A=[];rhs=[];rawg=[];counts=0
 for j in range(144,len(F)):
  Q=T[j];m0=Q.min(0);m1=Q.max(0);candidate=np.flatnonzero(np.all(T[:144].max(1)>=m0,1)&np.all(T[:144].min(1)<=m1,1))
  for i in candidate:
   R=T[i]
   if abs(area(Q))<1e-9 or abs(area(R))<1e-9:continue
   poly=clip(ccwpoly(Q),ccwpoly(R))
   if len(poly)<3 or abs(area(poly))<1e-9:continue
   counts+=1
   Qm=np.vstack([Q.T,np.ones(3)]);Rm=np.vstack([R.T,np.ones(3)])
   for v in poly:
    wf=np.linalg.solve(Qm,np.r_[v,1]);wb=np.linalg.solve(Rm,np.r_[v,1]);g=float(wf@x[F[j]]-wb@x[F[i]]);c=wf@B[F[j]]
    # actual seam equality, positive tiny smooth margin in relative interior
    dest=.10*min(1.,dist(v)/2.)
    if np.linalg.norm(c)<1e-10:
     assert g>=-2e-4,('fixed outer seam infeasible',k,g);continue
    A.append(c);rhs.append(dest-g);rawg.append(g)
 A=np.asarray(A);rhs=np.asarray(rhs);rawg=np.asarray(rawg)
 allB.append(A);allR.append(rhs);allM.append(B[3*n:]); 
 # Smooth lift nonnegative and limited 4.5px. Keep actual lateral maximum
 # at prior physical extent; no hidden full head change.
 oldMax=float((side*P0[:,0]/S).max());mx=np.minimum(np.full(len(P)-3*n,4.5),oldMax-x[3*n:])
 assert np.min(mx)>=-1e-8
 sideInfo.append((k,side,B,P,F,P0))
 info.append({'side':side,'trueProjectedOverlapTrianglePairs':counts,'linearOverlapCornerConstraints':len(A),'oldMinGapPx':float(rawg.min()),'oldViolatingCorners':int((rawg<0).sum()),'allowedMaximumLiftPx':4.5,'physicalLateralMaxLimitPx':oldMax})
 # Vertex lift limits expressed in same shared coefficient system.
 allB.extend([B[3*n:],-B[3*n:]]);allR.extend([np.zeros(len(mx)),-mx])
A=np.vstack(allB);rhs=np.concatenate(allR);B=np.vstack(allM)
# Linear feasibility first with same bounded field; no fallback point clamp.
feas=linprog(np.zeros(10),A_ub=-A,b_ub=-rhs,bounds=[(-10,10)]*10,method='highs')
r={'scope':'Actual C-shape ear front/back clearance, same side-domain and outer rim, one shared low-order smooth coupled X field, true per-overlap affine clearance. Not a production promotion or new source fit.','inputRejectedReceiptSha256':hashlib.sha256((D/(src+'-receipt.json')).read_bytes()).hexdigest(),'sourceActualParentSha256':hashlib.sha256((D/(oldstem+'.glb')).read_bytes()).hexdigest(),'sides':info,'constraintRows':len(A),'feasible':bool(feas.success),'feasibilityMessage':feas.message}
if not feas.success:
 (D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print(r);raise SystemExit('infeasible smooth clearance, no mesh/export')
# Strictly convex objective minimizes actual geometric displacement and
# weak coefficient norm under same fixed true overlap constraints.
K=B.T@B/max(1,len(B))+np.eye(10)*.003
cost=lambda q:float(q@K@q);grad=lambda q:2*K@q
sol=minimize(cost,feas.x,jac=grad,method='SLSQP',bounds=[(-10,10)]*10,constraints=[LinearConstraint(A,rhs,np.inf)],options={'maxiter':200,'ftol':1e-11})
res=A@sol.x-rhs;assert sol.success and res.min()>-2e-7,(sol.message,res.min())
r['solution']={'objective':cost(sol.x),'coefficientsPx':sol.x.tolist(),'minimumConstraintResidualPx':float(res.min()),'iterations':int(sol.nit),'solverSuccess':bool(sol.success)}
for k,side,B1,P,F,P0 in sideInfo:
 delta=B1@sol.x;G=P.copy();G[:,0]+=side*delta*S;G=G.astype(np.float32).astype(float)
 assert np.array_equal(G[:,1:],P[:,1:]) and np.array_equal(G[:108],P0[:108])
 N=norm(G,F).astype(np.float32);N[:36]=np.asarray(old[k]['N'],np.float32)[:36]
 out[k]['P']=G.tolist();out[k]['N']=N.tolist()
 u,l=facet(P0,F);v,m=facet(G,F);dot=(u*v).sum(1);own=exact(G,F,np.ones(len(F),bool))
 r['sides'][k-7].update({'minimumAreaRatio':float((m/l).min()),'minimumFacetDotVsBaseline':float(dot.min()),'strictOwnPairs':own.tolist(),'actualMaximumLiftPx':float(delta.max()),'actualMinimumLiftPx':float(delta.min()),'actualChangedP':int(np.any(G!=P0,axis=1).sum())})
X,I=weld(out[:11]);Z,J=weld(out);oldX,oldI=weld(old[:11]);assert np.array_equal(I,oldI)
st=exact(X,I,np.ones(len(I),bool));sta=exact(Z,J,np.ones(len(J),bool));E=edges(I);bd=sum(len(z)==1 for z in E.values());bad=sum(len(z)>2 or(len(z)==2 and z[0][1:]!=z[1][1:][::-1])for z in E.values())
r['physical']={'weldedV':len(X),'T':len(I),'neckBoundary':bd,'badEdges':bad,'actualStrictPairs':st.tolist(),'actualStrictIncludingPigmentPairs':sta.tolist(),'allNonEarPartsExact':all(out[i]==old[i]for i in range(15)if i not in (7,8))}
(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');(D/(stem+'-mesh.json')).write_text(json.dumps(out,indent=2)+'\n');print(r)
assert not len(st)and not len(sta)and not bad and bd==30 and all(not q['strictOwnPairs']and q['minimumAreaRatio']>.1 for q in r['sides'])
raw=(D/(oldstem+'.glb')).read_bytes();g,buf=parse(raw);buf=bytearray(buf)
for k in (7,8):
 pr=g['meshes'][k]['primitives'][0]
 for sem,key in [('POSITION','P'),('NORMAL','N')]:
  ai=pr['attributes'][sem];ac=g['accessors'][ai];vw=g['bufferViews'][ac['bufferView']];v=np.ndarray((ac['count'],3),dtype='<f4',buffer=buf,offset=vw.get('byteOffset',0)+ac.get('byteOffset',0),strides=(vw.get('byteStride',12),4));assert np.array_equal(v,np.asarray(old[k][key],np.float32));U=np.asarray(out[k][key],np.float32);v[:]=U
  if 'min'in ac:ac['min']=U.min(0).tolist()
  if 'max'in ac:ac['max']=U.max(0).tolist()
j=json.dumps(g,separators=(',',':')).encode();j+=b' '*((-len(j))%4);blob=struct.pack('<4sII',b'glTF',2,12+8+len(j)+8+len(buf))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(buf),0x004E4942)+buf
(D/(stem+'.glb')).write_bytes(blob);r['actualGlbSha256']=hashlib.sha256(blob).hexdigest();(D/(stem+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print('actual',r['actualGlbSha256'])
