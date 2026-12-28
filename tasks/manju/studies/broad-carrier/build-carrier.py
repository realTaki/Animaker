"""One original connected cubic semantic head cage, one Catmull-Clark.
Uses no predecessor positions, no reference asset mesh, no later optimizer."""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
import json,struct,hashlib,collections
D=Path(__file__).parent;C=json.loads((D/'controls.json').read_text());n=C['gridIntervalsPerCubeSide'];assert n==8
# Cube control topology, exact manifold common corner/edge indices.
idx={};Q=[];grid=[]
def vertex(q):
 q=tuple(int(v) for v in q)
 if q not in idx:idx[q]=len(grid);grid.append(q)
 return idx[q]
for axis in range(3):
 uv=[i for i in range(3)if i!=axis]
 for sign in [-1,1]:
  for i in range(-n//2,n//2):
   for j in range(-n//2,n//2):
    if axis==1 and sign==-1 and -2<=i<2 and -2<=j<2:continue
    qs=[]
    for a,b in [(i,j),(i+1,j),(i+1,j+1),(i,j+1)]:
     q=np.zeros(3,dtype=int);q[axis]=sign*n//2;q[uv]=[a,b];qs.append(q)
    nor=np.cross(qs[1]-qs[0],qs[2]-qs[0])
    if nor[axis]*sign<0:qs=qs[::-1]
    Q.append([vertex(q) for q in qs])
Q=np.array(Q,int);grid=np.asarray(grid)
def edges_of(Q):
 E=collections.defaultdict(list)
 for fi,q in enumerate(Q):
  for a,b in zip(q,np.roll(q,-1)):E[tuple(sorted((int(a),int(b))))].append((fi,int(a),int(b)))
 return E
def boundary_loop(Q):
 ed=edges_of(Q);b=[v[0][1:] for v in ed.values()if len(v)==1];bad=[v for v in ed.values()if len(v)>2 or len(v)==2 and v[0][1:]==v[1][1:]];assert not bad
 assert len({i for i,j in b})==len(b)==len({j for i,j in b})
 nex=dict(b);a=next(iter(nex));ring=[a];a=nex[a]
 while a!=ring[0]:assert len(ring)<len(b);ring.append(a);a=nex[a]
 assert len(ring)==len(b)
 return np.array(ring,int)
root=boundary_loop(Q);assert len(root)==16;assert np.all(grid[root,1]==-4)
ys=np.array(C['stationsH'])
X= PchipInterpolator(ys,C['lateralHalfSpanH']);F=PchipInterpolator(ys,C['frontBroadDepthH']);B=PchipInterpolator(ys,C['rearDepthH'])
def signpow(v,p):return np.sign(v)*abs(v)**p
def sample(q):
 q=q.astype(float);s=q/np.linalg.norm(q);rad=np.hypot(s[0],s[2]);y0=(s[1]+1)/2
 if rad<1e-12:return np.array([0.,y0,0.])
 ux=s[0]/rad;uz=s[2]/rad
 # Explicit chin meridian lowering is localized to the anterior underside;
 # no whole horizontal band of the nose/jaw is pushed to another depth.
 y=np.clip(y0-C['chinLoweringAmplitudeH']*np.exp(-((y0-C['chinLoweringCenterYH'])/C['chinLoweringSpreadH'])**2)*max(uz,0.)**2,0,1)
 # Rounded lower broad anterior plate; back remains an oval. High crown
 # nearly elliptical. Only the central positive-facing nose has extra relief.
 shape=(C['anteriorBroadPlatePowerMax']-2)*np.exp(-((y-C['anteriorBroadPlateHeightH'])/C['anteriorBroadPlateWidthH'])**2)
 # Depend smoothly on anterior direction; zero derivatives at dividing plane.
 power=2+shape*max(uz,0.)**.7
 x=float(X(y))*signpow(ux,2/power)
 z=(float(F(y)) if uz>=0 else float(B(y)))*signpow(uz,2/power)
 z+=C['noseLocalAmplitudeH']*np.exp(-((y-C['noseLocalCenterYH'])/C['noseLocalYSpreadH'])**2)*np.exp(-(x/C['noseLocalXSpreadH'])**2)*max(uz,0.)**8
 return np.array([x,y,z])
P=np.array([sample(q)for q in grid]);q0=grid[root][:,[0,2]].astype(float);angs=q0/np.linalg.norm(q0,axis=1,keepdims=True)
P[root]=np.c_[C['neckRootHalfXH']*angs[:,0],C['neckRootMeanYH']-C['neckRootAnteriorDropH']*angs[:,1],C['neckRootCenterZH']+C['neckRootHalfZH']*angs[:,1]]
head_count=len(P);face_count=len(Q);prev=root
# Exact shared root is single connected low quad topology, not attached
# independent neck cylinder. Boundary orientation is reversed across each join.
for y,wx,wz,cz in C['neckSubsequentRings']:
 r=np.arange(len(P),len(P)+len(root));P=np.vstack([P,np.c_[wx*angs[:,0],np.full(len(root),y),cz+wz*angs[:,1]]])
 new=np.array([[prev[(i+1)%len(root)],prev[i],r[i],r[(i+1)%len(root)]]for i in range(len(root))],int)
 Q=np.vstack([Q,new]);prev=r
bl=boundary_loop(Q);assert set(bl)==set(prev)
def cc(P,Q):
 ed=edges_of(Q);fk=P[Q].mean(1);Ekeys=list(ed);eid={k:i for i,k in enumerate(Ekeys)};ep=[]
 incE=collections.defaultdict(list);incF=collections.defaultdict(list);bd=collections.defaultdict(list)
 for key,v in ed.items():
  a,b=key;incE[a].append(key);incE[b].append(key)
  p=(P[a]+P[b])/2
  if len(v)==2:p=(P[a]+P[b]+fk[v[0][0]]+fk[v[1][0]])/4
  else:bd[a].append(b);bd[b].append(a)
  ep.append(p)
 for fi,q in enumerate(Q):
  for a in q:incF[a].append(fi)
 old=[]
 for i,p in enumerate(P):
  if i in bd:
   assert len(bd[i])==2;old.append(.75*p+.125*P[bd[i]].sum(0))
  else:
   k=len(incE[i]);assert k==len(incF[i]);F=fk[incF[i]].mean(0);R=np.array([(P[a]+P[b])/2 for a,b in incE[i]]).mean(0)
   old.append((F+2*R+(k-3)*p)/k)
 v=np.vstack([old,ep,fk]);f=[]
 for fi,q in enumerate(Q):
  for i,a in enumerate(q):
   b=q[(i+1)%4];z=q[(i-1)%4]
   f.append([a,len(P)+eid[tuple(sorted((int(a),int(b))))],len(P)+len(ep)+fi,len(P)+eid[tuple(sorted((int(z),int(a))))]])
 return v,np.array(f,int)
V,FQ=cc(P,Q);assert len(boundary_loop(FQ))==len(bl)*2
def tris(q):return q[:,[0,1,2,0,2,3]].reshape(-1,3)
def normals(p,f):
 n=np.zeros_like(p);c=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
 for i in range(3):np.add.at(n,f[:,i],c)
 return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
def write_glb(path,P,Q,name):
 P=P.astype('<f4');T=tris(Q).astype('<u4');N=normals(P.astype(float),T).astype('<f4');blob=bytearray();views=[];acs=[]
 for a,k,t,ctype in [(P,'VEC3',34962,5126),(N,'VEC3',34962,5126),(T.reshape(-1,1),'SCALAR',34963,5125)]:
  blob.extend(b'\0'*(-len(blob)%4));v=len(views);views.append(dict(buffer=0,byteOffset=len(blob),byteLength=a.nbytes,target=t));blob.extend(a.tobytes());acs.append(dict(bufferView=v,componentType=ctype,count=len(a),type=k,min=a.min(0).tolist(),max=a.max(0).tolist()))
 js={'asset':{'version':'2.0','generator':'Animake original Manju continuous connected editable cube cage'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0,'name':name}],'meshes':[{'name':name,'primitives':[{'attributes':{'POSITION':0,'NORMAL':1},'indices':2,'material':0,'mode':4}],'extras':{'actualQuadCount':len(Q)}}],'materials':[{'name':'neutral_clay','pbrMetallicRoughness':{'baseColorFactor':[.68,.60,.52,1.],'metallicFactor':0,'roughnessFactor':.88}}],'bufferViews':views,'accessors':acs,'buffers':[{'byteLength':len(blob)}]}
 blob.extend(b'\0'*(-len(blob)%4));js['buffers'][0]['byteLength']=len(blob);j=json.dumps(js,separators=(',',':')).encode();j+=b' '*(-len(j)%4)
 Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(j)+len(blob))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(blob),b'BIN\x00')+blob)
write_glb(D/'native-low.glb',P,Q,'original_control_quad_cage')
write_glb(D/'native-cc1.glb',V,FQ,'single_cc1_evaluated_skin')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Actual authored coordinates/quad indices separate from standard triangulated binary.
(D/'low-cage.json').write_text(json.dumps({'positionsH':P.tolist(),'quads':Q.tolist(),'headQuadCount':face_count,'neckRootIDs':root.tolist(),'neckBoundaryIDs':bl.tolist(),'sourceCubeGrid':grid.tolist()},indent=2)+'\n')
np.savez_compressed(D/'native-mesh.npz',lowP=P.astype('float32'),lowQ=Q,evalP=V.astype('float32'),evalQ=FQ)
res={'lowGLBSHA256':sha(D/'native-low.glb'),'evalGLBSHA256':sha(D/'native-cc1.glb'),'controlsSHA256':sha(D/'controls.json'),'low':[len(P),len(Q),len(tris(Q))],'eval':[len(V),len(FQ),len(tris(FQ))],'trueNeckBoundary':[len(bl),len(boundary_loop(FQ))],'originalCubeHeadVertices':head_count,'originalCubeHeadQuads':face_count,'neckQuads':len(Q)-face_count,'scope':'Independent original fixed cage, source-specific broad shape, no eye/mouth/ear/hair accessories, no candidate optimization'}
(D/'construction-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
