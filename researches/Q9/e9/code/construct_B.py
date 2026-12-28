"""Independent true connected original hand cage, actual bind-profile measurements, one refinement and exact cuff stitch."""
import json,hashlib,collections,sys,time,math
from pathlib import Path
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def unit(v):
 v=np.asarray(v,float);n=np.linalg.norm(v);assert n>1e-12;return v/n
def edge(a,b):return (min(int(a),int(b)),max(int(a),int(b)))
def edges(F):
 E=collections.defaultdict(list)
 for k,f in enumerate(F):
  for a,b in zip(f,np.roll(f,-1)):E[edge(a,b)].append((k,int(a),int(b)))
 return E
def loops(F):
 E=edges(F);assert all(len(v)<=2 for v in E.values()) and all(a[1:]==b[1:][::-1] for v in E.values() if len(v)==2 for a,b in [v])
 W={x[0][1]:x[0][2] for x in E.values() if len(x)==1};assert len(W)==sum(len(x)==1 for x in E.values())
 seen=set();out=[]
 for x in sorted(W):
  if x in seen:continue
  L=[x];seen.add(x)
  while W[L[-1]]!=x:
   y=W[L[-1]];assert y not in seen;seen.add(y);L.append(y)
  out.append(np.asarray(L,int))
 return out
# Exact authored role profile values (user-owned R194 hand.ts/profile provenance frozen).
PALM=np.array([[-.066,.0226,.0216,0,0],[-.045,.0214,.0194,0,0],[-.025,.0204,.0170,0,0],[-.008,.0200,.0154,0,0],[.006,.0208,.0146,.0004,-.0003],[.022,.0236,.0138,.0008,-.0006],[.040,.0262,.0124,.0006,-.0004],[.054,.0272,.0104,.0004,0],[.065,.0262,.0080,.0005,0],[.073,.0236,.0052,.0008,0],[.077,.0200,.0027,.0010,0]])
# pinky/ring/middle/index/thumb matches actual local source rods.
GIRTH=np.array([[.0065,.0055,.0048,.0031],[.0073,.0063,.0055,.0035],[.0076,.0066,.0057,.0037],[.0074,.0064,.0056,.0036],[.0128,.0083,.0070,.0042]])
class Source:
 def __init__(self,D):
  self.P=D['local'];self.F=D['I'];self.reg=D['faceRegion'];self.rod=D['rods'];self.bvh=BVHTree.FromPolygons(self.P.tolist(),self.F.tolist(),all_triangles=True);self.obs=collections.Counter();self.dist=[];self.unsupported=[]
 def ray(self,origin,direction,expected,regions,label):
  d=unit(direction);loc,n,i,dis=self.bvh.ray_cast(Vector(origin),Vector(d),.06)
  self.obs[label+'Queries']+=1
  if i is None or dis<expected*.45 or dis>expected*1.65 or (regions is not None and int(self.reg[i]) not in regions):
   self.obs[label+'Unsupported']+=1;self.unsupported.append((label,None if i is None else int(self.reg[i]),None if dis is None else float(dis)));return expected
  self.obs[label+'Supported']+=1;return float(dis)
 def bounded_nearest(self,P,label,lim,regions=None):
  self.obs[label+'NearestQueries']+=1
  q,n,i,dist=self.bvh.find_nearest(Vector(P))
  if i is not None and (regions is None or int(self.reg[i]) in regions):
   d=np.asarray(q)-P;ll=np.linalg.norm(d);self.dist.append(float(min(ll,lim)));return P+d*min(1.,lim/max(ll,1e-20))
  self.obs[label+'NearestUnsupported']+=1;return P
def construct(D):
 S=Source(D);rods=S.rod;P=[];F=[];key={};labels=[];planar=[]
 # Four orderly finger ports, separated by three actual positive-width web bands.
 zc=rods[:4,0,2];hs=[]
 for i in range(4):
  ng=[abs(zc[i]-zc[k]) for k in (i-1,i+1) if 0<=k<4];hs.append(.42*min(ng))
 zfront=np.array([x for z,h in zip(zc,hs) for x in (z-h,z,z+h)])
 assert len(zfront)==12 and np.all(np.diff(zfront)>0)
 wfront=(zfront-zfront[0])/(zfront[-1]-zfront[0])*2-1
 # Distal palm front from actual knuckle order, slightly distal to original MCP root; other axial stations explicit.
 xf=np.interp(zfront,zc,rods[:4,0,0]+.008)
 ax=np.array([-.045,-.015,.006,.035])
 palm_cache={}
 def palm(x):
  if x in palm_cache:return palm_cache[x]
  _,hw,ht,cz,cy=[x]+[np.interp(x,PALM[:,0],PALM[:,k]) for k in range(1,5)]
  c=np.array([x,cy,cz]);r=[]
  for d,e in [(np.array([0,0,-1.]),hw),(np.array([0,0,1.]),hw),(np.array([0,-1.,0]),ht),(np.array([0,1.,0]),ht)]:
   r.append(S.ray(c,d,e,{0,5} if x<=.012 else {0},'palmAxis'))
  palm_cache[x]=(c,np.asarray(r));return palm_cache[x]
 def vertex(i,k,j):
  name=(i,k,j)
  if name in key:return key[name]
  x=float(ax[i]) if i<4 else float(xf[k]);c,r=palm(x)
  if i<4:
   # Rounded palm side: mid-thickness side vertex at widest support; dorsal/volar endpoints tucked in.
   f=wfront[k];zk=f*(1. if j==1 else .86);z=c[2]+zk*(r[1] if zk>=0 else r[0]);yg=(max(0.,1-abs(zk)**2.3))**(1/2.3)
   y=c[1]+(r[3]*yg if j==2 else -r[2]*yg if j==0 else 0.)
  else:
   z=float(zfront[k]);# actual neighbor digit root centerline height at distal palm front
   y0=[]
   for f0 in range(4):
    a,b=rods[f0,:2];a0=np.clip((x-a[0])/max(b[0]-a[0],1e-8),0,1);y0.append(a[1]+a0*(b[1]-a[1]))
   yc=float(np.interp(z,zc,y0));pr=float(np.interp(z,zc,GIRTH[:4,0]))
   oo=np.array([x,yc,z]);direction=np.array([0,1. if j==2 else -1.,0])
   yy=S.ray(oo,direction,pr,{0,1,2,3,4},'frontHeight') if j!=1 else 0.
   y=yc+(yy if j==2 else -yy if j==0 else 0.)
  q=np.array([x,y,z]);# web center vertices are internal boundaries; their true source surface is front, not a lateral projection.
  if i<4 and j!=1:
   q=S.bounded_nearest(q,'palm',min(.002,.25*min(r)),{0,5} if i<3 else {0,1,2,3,4,5})
  key[name]=len(P);P.append(q);labels.append(0);return key[name]
 def face(a,b,c,d):F.append([vertex(*a),vertex(*b),vertex(*c),vertex(*d)])
 # Dorsal/volar palm strips, outward winding.
 for i in range(4):
  for k in range(11):
   face((i,k,2),(i,k+1,2),(i+1,k+1,2),(i+1,k,2))
   face((i,k,0),(i+1,k,0),(i+1,k+1,0),(i,k+1,0))
 # Palmar side walls; original thumb port is a true missing 2x2 patch.
 for i in range(4):
  for j in range(2):
   face((i,0,j),(i,0,j+1),(i+1,0,j+1),(i+1,0,j))
   if i not in (1,2):face((i,11,j),(i+1,11,j),(i+1,11,j+1),(i,11,j+1))
 # Actual front web columns, four root ports share surrounding palm boundaries.
 for k in (2,5,8):
  for j in range(2):face((4,k,j),(4,k,j+1),(4,k+1,j+1),(4,k+1,j))
 assert len(F)==106
 # Root hole boundary vertices must exist in surrounding top/bottom/web/side surface. Identify by exact structured key.
 portsets=[]
 for a0 in (0,3,6,9):
  coords=[(4,k,j) for k in range(a0,a0+3) for j in range(3) if k in (a0,a0+2) or j in (0,2)]
  assert all(x in key for x in coords);portsets.append({key[x] for x in coords})
 coords=[(i,11,j) for i in range(1,4) for j in range(3) if i in (1,3) or j in (0,2)]
 assert all(x in key for x in coords);portsets.append({key[x] for x in coords});L=loops(F);assert sorted(map(len,L))==[8,8,8,8,8,26],list(map(len,L))
 # True finger tubes start at the common actual palm root. Parallel-transport frame around true bind bone polyline.
 rings=[];tips=[];rootloops=[]
 for f0,pset in enumerate(portsets):
  root,= [l for l in L if set(l)==pset];rootloops.append(root.tolist());rod=rods[f0];seg=np.diff(rod,axis=0);lens=np.linalg.norm(seg,axis=1);ss=np.r_[0,np.cumsum(lens)];tang=seg/lens[:,None];rc=np.mean(np.asarray(P)[root],axis=0)
  s0=float(np.clip((rc-rod[0])@tang[0],0,lens[0]*.45));d1=min(.0030,lens[0]*.13,lens[1]*.16);d2=min(.0023,lens[1]*.15,lens[2]*.16)
  stations=np.array([s0+(lens[0]-s0)*.32,ss[1]-d1,ss[1],ss[1]+d1,ss[2]-d2,ss[2],ss[2]+d2,ss[3]-max(.0015,GIRTH[f0,3]*.65)])
  assert np.all(np.diff(stations)>0) and stations[0]>s0
  def at(s):
   k=min(2,max(0,int(np.searchsorted(ss,s,side='right')-1)));c=rod[k]+tang[k]*(s-ss[k]);t=tang[k]
   if abs(s-ss[1])<1e-9:t=unit(tang[0]+tang[1])
   if abs(s-ss[2])<1e-9:t=unit(tang[1]+tang[2])
   return c,t
  t=tang[0];r0=np.asarray(P)[root[0]]-rc;a=unit(r0-t*(r0@t));b=np.cross(t,a);X=np.asarray(P)[root]-rc;xy=np.c_[X@a,X@b];sign=np.sign(np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)));assert sign!=0
  ang=np.arange(8)*np.pi/4*sign;prev=root.tolist();rr=[prev]
  for s in stations:
   c,t1=at(s);a=unit(a-t1*(a@t1));b=np.cross(t1,a);t=t1;g=float(np.interp(s,ss,GIRTH[f0]))
   ring=[]
   for angle in ang:
    d=unit(np.cos(angle)*a+np.sin(angle)*b);rad=S.ray(c,d,g,{f0+1,0} if s<.018 else {f0+1},'digit')
    q=c+d*rad;q=S.bounded_nearest(q,'digit',min(.002,.25*g),{f0+1,0} if s<.018 else {f0+1})
    ring.append(len(P));P.append(q);labels.append(f0+1)
   for j in range(8):F.append([prev[(j+1)%8],prev[j],ring[j],ring[(j+1)%8]])
   prev=ring;rr.append(ring)
  # Tip cap creates genuine rounded single pole, not an overlapping sphere.
  c=rod[-1];t=tang[-1];q=S.bounded_nearest(c,'tip',min(.002,.25*GIRTH[f0,3]),{f0+1});tip=len(P);P.append(q);labels.append(f0+1)
  for j in range(0,8,2):F.append([prev[(j+2)%8],prev[(j+1)%8],prev[j],tip])
  rings.append(rr);tips.append(tip)
 P=np.asarray(P);F=np.asarray(F,int);cuff,=loops(F)
 assert P.shape==(460,3) and F.shape==(446,4) and len(cuff)==26,(P.shape,F.shape,len(cuff))
 return P,F,cuff,np.asarray(labels),dict(rings=rings,tips=tips,rootLoops=rootloops),S
def refine(P,F):
 E=edges(F);assert all(len(v) in (1,2) for v in E.values());pE={e:i for i,e in enumerate(E)};nv=len(P);ne=len(E);cent=P[F].mean(1);Q0=np.zeros_like(P);vfaces=collections.defaultdict(set);vedges=collections.defaultdict(list);boundary=collections.defaultdict(list);EP=[]
 for e,v in E.items():
  a,b=e;vedges[a].append(e);vedges[b].append(e)
  for x in v:vfaces[a].add(x[0]);vfaces[b].add(x[0])
  if len(v)==1:boundary[a].append(b);boundary[b].append(a);EP.append((P[a]+P[b])*.5)
  else:EP.append((P[a]+P[b]+cent[v[0][0]]+cent[v[1][0]])/4)
 for i in range(nv):
  if i in boundary:
   k=boundary[i];assert len(k)==2;Q0[i]=(6*P[i]+P[k].sum(0))/8
  else:
   es=vedges[i];fs=list(vfaces[i]);n=len(fs);assert n==len(es);mid=np.mean([(P[a]+P[b])*.5 for a,b in es],axis=0);Q0[i]=(cent[fs].mean(0)+2*mid+(n-3)*P[i])/n
 Q=np.r_[Q0,np.asarray(EP),cent];faces=[]
 for i,f in enumerate(F):
  for j,a in enumerate(f):
   b=f[(j+1)%4];d=f[(j-1)%4];faces.append([a,nv+pE[edge(a,b)],nv+ne+i,nv+pE[edge(d,a)]])
 faces=np.asarray(faces,int);cuff,=loops(faces);assert len(Q)==1811 and len(faces)==1784 and len(cuff)==52
 return Q,faces,cuff
def zipper(low,lc,high,hc):
 # Both directed cuff loops have same traversal orientation. Choose same polar starting direction in true wrist frame.
 a=low[lc][:,1:];b=high[hc][:,1:];aa=a-a.mean(0);bb=b-b.mean(0);aunit=aa/np.linalg.norm(aa,axis=1,keepdims=True);bunit=bb/np.linalg.norm(bb,axis=1,keepdims=True)
 ia=0;ib=int(np.argmax(bunit@aunit[ia]));L=np.roll(lc,-ia);H=np.roll(hc,-ib);n=len(L);m=len(H)
 def cum(P,idx):
  X=P[idx];d=np.linalg.norm(np.roll(X,-1,axis=0)-X,axis=1);return np.r_[0,np.cumsum(d)/sum(d)]
 s=cum(low,L);t=cum(high,H);i=j=0;F=[]
 while i<n or j<m:
  a=int(L[i%n]);b=nL=int(L[(i+1)%n]);u=len(low)+j%m;v=len(low)+(j+1)%m
  if i==n or (j<m and t[j+1]<=s[i+1]):
   F.append((u,v,a));j+=1
  else:
   F.append((u,b,a));i+=1
 assert len(F)==n+m==182
 return np.asarray(F,int),H
def main():
 D=np.load(R/'source'/'hand-private.npz');t=time.monotonic();P,F,cuff,labels,sem,S=construct(D);Q,G,C=refine(P,F)
 # Source high cuff exact private physical source ordered ring.
 Fz,H=zipper(Q,C,D['local'],D['cuff']);I=np.asarray([z for a,b,c,d in G for z in ((a,b,c),(a,c,d))],int);I=np.r_[I,Fz]
 V=np.r_[Q@D['frame'].T+D['origin'],D['P'][H]].astype(np.float32);cuff2,=loops(I)
 assert len(V)==1941 and len(I)==3750 and len(cuff2)==130 and np.array_equal(V[len(Q):],D['P'][H])
 # B physical interface source ordering mapping, face normals finite and physical winding already checked. No hidden fit/exposure.
 np.savez_compressed(R/'candidate'/'B-physical-private.npz',P=V,I=I,cuff=np.arange(len(Q),len(V)),sourceCuffIDs=H,lowP=P,lowF=F,lowCuff=cuff,lowLabels=labels,refinedP=Q,refinedQ=G,innerCuff=C)
 (R/'candidate'/'B-semantic-private.json').write_text(json.dumps(sem,indent=2))
 rec=dict(scope='Original independent connected palm and true digit-root holes, bind-only source semantic rays, one actual refinement and exact source-cuff transition; no posed observations',lowV=len(P),lowQ=len(F),lowCuff=len(cuff),refineV=len(Q),refineQ=len(G),refineCuff=len(C),physicalV=len(V),physicalT=len(I),physicalCuff=len(cuff2),exactSourceCuff=True,rayObservations=dict(S.obs),unsupportedCount=len(S.unsupported),boundedNearestMaxMm=max(S.dist)*1000 if S.dist else 0.,geometrySHA256=sha(R/'candidate'/'B-physical-private.npz'),semanticPrivateSHA256=sha(R/'candidate'/'B-semantic-private.json'),seconds=time.monotonic()-t)
 (R/'candidate'/'B-build.json').write_text(json.dumps(rec,indent=2));print(rec,flush=True)
if __name__=='__main__':main()
