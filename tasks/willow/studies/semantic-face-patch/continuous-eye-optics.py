#!/usr/bin/env python3
"""Source-guided shallow optics in the two actual original carrier openings.
Independent skin aperture exact; an actual under-lid rim joins it to a recessed
curved optical surface. Iris is a separate nonoverlapping subregion of that
same surface. Upper lashes follow real original skin facets with a tiny
fixed physical offset; no camera-dependent adjustment and no source pixels.
"""
from pathlib import Path
import os
import numpy as np,json,hashlib
from collections import defaultdict
from PIL import Image
import sys
BASE=Path(__file__).resolve().parents[4];D=Path(os.environ['ANIMAKE_WILLOW_STUDY_DIR']) if 'ANIMAKE_WILLOW_STUDY_DIR' in os.environ else BASE/'dist/face-semantic-study'
sys.path.insert(0,str(BASE/'base/qa'));from strict_crossing_gate import exact
from planar_surface_cut import cross,area,key,clean,inside,clip,on_segment,ccwpoly,arrangement,triangulate
S=.414/350;src='continuous-eyes-extracted';out='continuous-eye-optics'
parts=json.loads((D/(src+'-mesh.json')).read_text());old=json.loads((D/'continuous-base-local-c1-mesh.json').read_text())[0]
oldP=np.asarray(old['P'],np.float32).astype(float);oldF=np.asarray(old['F'])
# All unchanged actual physical skin P/N/I from the proven aperture candidate.
skin=parts[0];skin['material']='skin';skin['name']='Continuous original face skin (exact prior aperture shell)';skin['faces']=skin['F']
final=[skin];reports=[]
def px(P):return np.c_[140+P[:,0]/S,175-(P[:,1]-1.615)/S]
def normals(P,F):
 n=np.zeros_like(P);q=P[F];f=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for c in range(3):np.add.at(n,F[:,c],f)
 l=np.linalg.norm(n,axis=1);assert np.all(l>1e-15);return n/l[:,None]
def edge_map(F):
 e=defaultdict(list)
 for i,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 assert all(len(z)<=2 and (len(z)!=2 or z[0]==z[1][::-1])for z in e.values())
 return e
def part(name,P,F,N,mat,UV=None):
 d={'name':name,'P':np.asarray(P,np.float32).tolist(),'N':np.asarray(N,np.float32).tolist(),'F':np.asarray(F,int).tolist(),'faces':np.asarray(F,int).tolist(),'material':mat}
 if UV is not None:d['UV']=np.asarray(UV,np.float32).tolist()
 return d
def compact(name,P,F,N,mat,UV=None):
 A=np.asarray(F,int);ids=np.unique(A);mp={int(i):j for j,i in enumerate(ids)}
 return part(name,P[ids],[[mp[int(a)]for a in t]for t in A],N[ids],mat,None if UV is None else UV[ids])
def distance_to_segments(P,seg):
 a,b=seg[:,0],seg[:,1];d=b-a;l=(d*d).sum(1);t=np.clip(((P[:,None,:]-a)*d).sum(2)/l,0,1);return np.linalg.norm(P[:,None,:]-(a+t[:,:,None]*d),axis=2).min(1)
for j,p in enumerate(parts[1:]):
 side=1 if j==0 else -1;name='R'if side>0 else 'L'
 P=np.asarray(p['P'],np.float32).astype(float);N=np.asarray(p['N'],np.float32).astype(float);F=np.asarray(p['F'],int);X=px(P)
 edges=[z[0]for z in edge_map(F).values()if len(z)==1];rim=np.unique(edges)
 # Scale in image-plane about actual source eye aperture center by 96.8%,
 # recessed 0.75 mm (fixed world z). Smoothly bulge the interior at most
 # 0.35 mm relative to rim. No globe and no inflated pad.
 c=np.array([140+side*45.5,185.6]);X1=c+.968*(X-c)
 d=distance_to_segments(X,X[np.asarray(edges)])
 P1=P.copy();P1[:,0]=(X1[:,0]-140)*S;P1[:,1]=1.615+(175-X1[:,1])*S
 P1[:,2]-=.00075;P1[:,2]+=.00035*np.clip(d/9,0,1)**2*(3-2*np.clip(d/9,0,1))
 # Retain exact actual shape, split a real iris region only. The ellipse
 # deliberately touches the upper/lower aperture where source iris is
 # naturally cut off. Actual blue texture is original procedural pigment.
 ic=np.array([140+side*44.7,185.7]);ir=np.array([12.1,16.8])
 phi=np.linspace(0,2*np.pi,40,endpoint=False)
 ell=ic+np.c_[np.cos(phi)*ir[0],np.sin(phi)*ir[1]]
 gp=P1.tolist();pool={};scl=[];iris=[];srcfaces=[]
 def lift(z,T,tri):
  b=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1])
  assert b.min()>-1e-7
  if b.max()>1-1e-8:return int(tri[np.argmax(b)])
  pp=b@P1[tri];pk=tuple(np.round(pp,8))
  if pk in pool:return pool[pk]
  i=len(gp);gp.append(pp.tolist());pool[pk]=i;return i
 for k,tri in enumerate(F):
  T=X1[tri];Tccw=ccwpoly(T);Q=clip(Tccw,ell)
  if len(Q)<3 or area(Q)<=1e-7:scl.append(tri.tolist());continue
  loops=arrangement(Tccw,Q)
  assert abs(sum(area(z)for z in loops)+area(Q)-area(Tccw))<1e-5
  for poly,target in [(Q,iris)]+[(z,scl)for z in loops]:
   for t in triangulate(poly):target.append([lift(z,T,tri)for z in t[::-1]])
 gp=np.asarray(gp,np.float32).astype(float);A=np.asarray(scl+iris,int);gn=normals(gp,A);bd=[z[0]for z in edge_map(A).values()if len(z)==1]
 # The iris cut may introduce boundary points on the inner optical ring.
 # Match actual original inner-rim edges, triangulate the skin collar to
 # each sorted inner edge split while keeping every old outer edge untouched.
 inner=px(gp);bids=np.unique(bd);lp=np.vstack([P[rim],gp[bids]]);outermap={int(a):i for i,a in enumerate(rim)};innermap={int(a):len(rim)+i for i,a in enumerate(bids)};lf=[]
 for a,b in edges:
  q=inner[[a,b]];d2=q[1]-q[0]
  hit=[int(i)for i in bids if on_segment(inner[i],q[0],q[1],2e-4)]
  hit.sort(key=lambda i:np.dot(inner[i]-q[0],d2))
  assert hit[0]==a and hit[-1]==b,(name,a,b,hit)
  oa,ob=outermap[a],outermap[b];ii=[innermap[i]for i in hit]
  lf.append([oa,ob,ii[-1]])
  for u,v in zip(ii[:0:-1],ii[-2::-1]):lf.append([oa,u,v])
 lf=np.array(lf,int);ln=normals(lp,lf)
 # Keep old physical outer skin normals EXACT. Blend inner shared surface
 # shading only between the true liner and optical surface. Physical checks
 # always use triangle planes separately.
 for a in rim:ln[outermap[int(a)]]=N[a]
 for a in bids:
  k=innermap[a];v=ln[k]+gn[a];v/=np.linalg.norm(v);ln[k]=v;gn[a]=v
 uv=(inner-ic)/(2*ir)+.5 # explicit glTF top-left image UV (no flipY)
 final.append(part(name+' actual inner-lid ring',lp,lf,ln,'lid'))
 final.append(compact(name+' actual sclera region',gp,scl,gn,'sclera'))
 final.append(compact(name+' actual iris region',gp,iris,gn,'iris',uv))
 reports.append({'eye':name,'originalOpticalV':len(P),'originalOpticalT':len(F),'recessedOpticalV':len(gp),'recessedOpticalT':len(A),'irisT':len(iris),'scleraT':len(scl),'linerT':len(lf),'outerRim':len(rim),'innerRim':len(bids)})
# Source observed upper lash main arch and tapered lateral accent. Deliberate
# separate fixed surface pigment, not eye aperture, not postprocess outline.
# Original source crop manually read, no copied source texture. Build through
# exact triangle clipping/lifting to same carrier, never a volume or tube.
L=np.array([(163.5,176),(170,167),(180,163),(190,162.5),(200,164.5),(208.5,168),(216,166.5),(213,171),(220,176),(227.2,178),(220,181),(216,181.5),(211,189),(212.5,183),(210.7,179),(202.5,173),(194.5,170),(186.5,169.2),(178.5,170.5),(171.8,174.7),(168.5,181),(166,177.5)])
# Get original plain actual smooth skin point normals by stable carrier IDs.
oN=np.zeros_like(oldP);old_ids=np.asarray(skin['carrierVertexIds']);SN=np.asarray(skin['N']);m=old_ids<len(oldP);oN[old_ids[m]]=SN[m]
for p in parts[1:]:
 oi=np.asarray(p['carrierVertexIds']);m=oi<len(oldP);oN[oi[m]]=np.asarray(p['N'])[m]
assert np.min(np.linalg.norm(oN,axis=1))>.99
XY=px(oldP)
for side in [1,-1]:
 ll=L.copy();ll[:,0]=140+side*(ll[:,0]-140);decomp=triangulate(ccwpoly(ll));op=[];on=[];of=[];pl={}
 for k,tr in enumerate(oldF):
  T=XY[tr]
  if area(T)>=-1e-5 or oldP[tr,2].mean()<.035:continue
  if np.any(T.max(0)<ll.min(0)) or np.any(T.min(0)>ll.max(0)):continue
  for t in decomp:
   q=clip(ccwpoly(T),t)
   if len(q)<3 or area(q)<1e-5:continue
   for tj in triangulate(q):
    ids=[]
    for z in tj[::-1]:
     b=np.linalg.solve(np.vstack([T.T,np.ones(3)]),np.r_[z,1]);pp=b@oldP[tr];nn=b@oN[tr];nn/=np.linalg.norm(nn);pp+=nn*.00032
     ky=tuple(np.round(pp,8))
     if ky not in pl:pl[ky]=len(op);op.append(pp.tolist());on.append(nn.tolist())
     ids.append(pl[ky])
    if len(set(ids))==3:of.append(ids)
 P=np.asarray(op,np.float32).astype(float);N=np.asarray(on,np.float32).astype(float);F=np.asarray(of,int)
 q=P[F];a=np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1);F=F[a>1e-12]
 final.append(compact(('R'if side>0 else 'L')+' fixed upper eyelash surface',P,F,N,'ink'))
# Physical weld across separate shared topology: all skin + actual lid/optic,
# exclude ink attachment from physical skin shell manifold check.
def welded(parts):
 W=[];K={};FF=[]
 for p in parts:
  m=[]
  for v in np.asarray(p['P'],np.float32):
   k=tuple(v)
   if k not in K:K[k]=len(W);W.append(v.tolist())
   m.append(K[k])
  FF.extend([[m[a]for a in tr]for tr in p['F']])
 return np.asarray(W,float),np.asarray(FF,int)
WP,WF=welded(final[:-2]);em=edge_map(WF);bd=[k for k,z in em.items()if len(z)==1];assert len(bd)==30,('physical boundary',len(bd))
strict=exact(WP,WF,np.ones(len(WF),bool));assert len(strict)==0,('physical strict',strict[:8])
# Ink physical surface offset is small; independently check no strict
# intersection against physical assembly and self. Adjacent/copanar intentional
# shared front pigment edges are NOT a claim about global hidden surface.
W2,F2=welded(final);strictall=exact(W2,F2,np.ones(len(F2),bool))
# Original independent blue iris texture: analytic iris rings, faint fiber
# strokes and small highlight, no source image pixels or view-driven UV.
size=256;y,x=np.mgrid[0:size,0:size];X=(x-size*.5)/(size*.5);Y=(y-size*.5)/(size*.5);r=np.sqrt(X*X+Y*Y);a=np.arctan2(Y,X)
v=np.clip((Y+1)/2,0,1);c=(np.array([57,77,98])[None,None,:]*(1-v[...,None])+np.array([149,168,188])[None,None,:]*v[...,None])
fiber=(np.sin(37*a+.8*np.sin(a*17))+.5*np.cos(67*a))*(np.clip(r-.36,0,.55)/.55);c+=fiber[...,None]*5
# upper shadow and dark thin limbus
lm=np.clip((r-.86)/.12,0,1);lm=lm**2*(3-2*lm);c=c*(1-lm[...,None])+np.array([46,56,69])*lm[...,None]
pupil=((X/.235)**2+((Y+.025)/.395)**2);w=np.clip((1.04-pupil)/.17,0,1);c=c*(1-w[...,None])+np.array([45,61,76])*w[...,None]
# Fine opaque fixed highlight, camera-invariant local pigment.
hx=((X+.36)/.13)**2+((Y+.39)/.12)**2;h=np.clip((1.3-hx)/.55,0,1);c=c*(1-h[...,None])+np.array([232,239,242])*h[...,None]
Image.fromarray(np.uint8(np.clip(c,0,255))).save(D/(out+'-iris.png'))
r={'scope':'Original true fixed 3D recessed optical assembly. Physical surface skin unchanged, independent true conformal open sclera and iris regions share actual boundary with lid; fixed upper dark lash pigment geometry; analytic clean iris color on actual iris surface, no source pixels. No mouth/ear/brow/animation; aesthetic candidate only.',
'parentSha256':hashlib.sha256((D/(src+'.glb')).read_bytes()).hexdigest(),'skinPNIExact':all(np.array_equal(final[0][k],parts[0][k])for k in ('P','N','F')),'eye':reports,
'physicalWeldedV':len(WP),'physicalT':len(WF),'physicalBoundaryEdges':len(bd),'physicalStrictSelf':len(strict),
'withInkPhysicalStrictPairs':len(strictall),'withInkStrictPairIds':strictall.tolist(),'parts':[{'name':p['name'],'V':len(p['P']),'T':len(p['F']),'material':p['material']}for p in final]}
(D/(out+'-mesh.json')).write_text(json.dumps(final,indent=2)+'\n');(D/(out+'-receipt.json')).write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items()if k!='withInkStrictPairIds'})
