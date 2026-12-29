"""Append actual paired-sheet native GLB, preserving existing head/body
accessors, skin, clips. Closed physical maps and exact rest-world weight field."""
import sys,json,struct,copy,time,hashlib,math
from pathlib import Path
import numpy as np
D=Path(__file__).parent;R=Path(__import__('os').path.expandvars('${ANIMAKE_REPO}'))
sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB
T=time.monotonic();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
base=Path(sys.argv[1]);meshfile=Path(sys.argv[2]);out=Path(sys.argv[3]);head=PosedGLB(base);doc=copy.deepcopy(head.doc);buf=bytearray(head.file.bin)
d=json.loads(meshfile.read_text());scene=doc['scenes'][doc.get('scene',0)]
def add(A,typ,ct=5126,bounds=False,target=None):
 A=np.ascontiguousarray(A,dtype={5126:'<f4',5125:'<u4',5123:'<u2'}[ct]);buf.extend(b'\0'*(-len(buf)%4));o=len(buf);raw=A.tobytes();buf.extend(raw);v=len(doc['bufferViews']);bv=dict(buffer=0,byteOffset=o,byteLength=len(raw))
 if target:bv['target']=target
 doc['bufferViews'].append(bv);a=dict(bufferView=v,componentType=ct,count=len(A),type=typ)
 if bounds:a['min']=A.reshape(len(A),-1).min(0).tolist();a['max']=A.reshape(len(A),-1).max(0).tolist()
 i=len(doc['accessors']);doc['accessors'].append(a);return i
def line(c):
 a=np.array(c,float)/255
 return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
# Material color comes from per-lock surface field; geometry/actual clay independent.
mi=len(doc['materials']);doc['materials'].append(dict(name='Manju layered hair / editable fixed pigment',pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],roughnessFactor=.94,metallicFactor=0),doubleSided=False))
def weights(p):
 y=p[:,1];k=np.clip((y-1.17)/.25,0,1);k=k*k*(3-2*k)
 h=.24+.76*k;ch=(1-h)*.65;ne=1-h-ch
 return np.tile([5,4,3,0],(len(p),1)),np.c_[h,ne,ch,np.zeros(len(p))]
def normal(p,f):
 n=np.zeros_like(p);q=p[f];a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for k in range(3):np.add.at(n,f[:,k],a)
 n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);return n
rec=[]
for i,l in enumerate(d['results']):
 mm=l['mesh'];P=np.array(mm['P'],float);F=np.array(mm['F'],int);N=normal(P,F);ring=mm['rings'];U=np.zeros((len(P),2));C=np.zeros((len(P),3));station=np.zeros(len(P),int);all_t=l['gridRows']
 pink=l['category']=='under-pink';baseRGB=np.array([177,86,116])if pink else np.array([61,55,69])
 # Actual source pigment palette inferred from observed purple-charcoal
 # hair and pink inner ends, local roof/rail contrast. Geometry stays fixed.
 for k,rr in enumerate(ring):
  for j,v in enumerate(rr):
   u=j/max(len(rr),1); t=all_t[k];U[v]=[u,t];station[v]=k
   across=.5+.5*np.cos(2*np.pi*(u-.22))
   # Narrow irregular crown shine, not a global opaque ring.
   yy=P[v,1];phase=.008*np.sin(1.3*i)+.004*np.cos(9*u+i)
   band=np.exp(-((yy-(1.535+phase))/.0125)**2) if l['category'].startswith('crown')else 0.
   mult=(.85+.15*across) if pink else (.83+.20*across)
   c=baseRGB*mult
   c+= (np.array([36,31,37])*band*(.4+.6*across)) if not pink else (np.array([26,16,19])*t)
   # Fine pigment along intentional trough edges, no dark ring at tip.
   if j==0 and len(rr)>1:c*=.88
   C[v]=line(np.clip(c,0,255))
 used=set(v for rr in ring for v in rr)
 for k in set(range(len(P)))-used:
  # explicit true finite end-cap center
  adjacent=ring[0] if P[k,1]>=P[ring[len(ring)//2][0],1]else ring[-1]
  U[k]=[.5,float(U[adjacent[0],1])];C[k]=C[adjacent].mean(0);station[k]=station[adjacent[0]]
 # UV seam only: retain exact physical P/N/J/W/Color mapping for duplicated
 # display rows; seam-spanning triangles use U=1 copy, no geometric weld bug.
 pv=P.tolist();nv=N.tolist();uv=U.tolist();cc=C.tolist();mapping=list(range(len(P)));ii=[];dup={}
 for f in F:
  u=U[f,0];ids=[]
  seam=(max(u)-min(u)>.5)
  for v in f:
   v=int(v)
   if seam and U[v,0]<.30 and len(ring[station[v]])>1:
    if v not in dup:
     dup[v]=len(pv);pv.append(P[v].tolist());nv.append(N[v].tolist());uv.append([float(U[v,0]+1),float(U[v,1])]);cc.append(C[v].tolist());mapping.append(v)
    ids.append(dup[v])
   else:ids.append(v)
  ii.append(ids)
 pp=np.array(pv);jj,ww=weights(pp)
 at=dict(POSITION=add(pp,'VEC3',bounds=True,target=34962),NORMAL=add(nv,'VEC3',target=34962),TEXCOORD_0=add(uv,'VEC2',target=34962),COLOR_0=add(cc,'VEC3',target=34962),JOINTS_0=add(jj,'VEC4',5123,target=34962),WEIGHTS_0=add(ww,'VEC4',target=34962))
 prim=dict(attributes=at,material=mi,indices=add(np.array(ii).reshape(-1),'SCALAR',5125,target=34963));name='new-hair.'+l['name'];mesh=len(doc['meshes']);doc['meshes'].append(dict(name=name,primitives=[prim],extras={'physicalVertexMap':mapping,'physicalVertices':len(P),'guideRows':l['gridRows'],'semanticLock':l['name']}))
 n=len(doc['nodes']);doc['nodes'].append(dict(name=name,mesh=mesh,skin=0));scene['nodes'].append(n)
 rec.append(dict(name=name,category=l['category'],nativeVertices=len(pp),physicalVertices=len(P),triangles=len(F),sampleRows=len(ring),denseRows=l['originalRows'],sampleDeviationMM=l['selection']['maxOriginalSampleDeviation']*1000,signedVolumeMM3=mm['signedVolume']*1e9,UVSeamDuplicate=len(dup)))
buf.extend(b'\0'*(-len(buf)%4));doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':')).encode();j+=b' '*(-len(j)%4);out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(buf),len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
m=PosedGLB(out);p=m.parts();oldparts=head.parts()
# Verified unchanged actual source positions and native original animation binding.
oldby={x.name:x for x in oldparts};newby={x.name:x for x in p}
assert all(np.array_equal(x.points,newby[n].points)and np.array_equal(x.triangles,newby[n].triangles)for n,x in oldby.items())
assert m.doc['animations']==head.doc['animations'];assert m.doc['skins']==head.doc['skins'];assert bytes(m.file.bin[:len(head.file.bin)])==bytes(head.file.bin)
# Crown shared edge rows: native render Float32 position and common skin weights exactly same.
pairs=[]
for i in range(15):
 A=d['results'][i];B=d['results'][(i+1)%15];a=np.array(A['mesh']['P'],np.float32)[A['mesh']['railIndices']['right'][:A['rootStationCount']]];b=np.array(B['mesh']['P'],np.float32)[B['mesh']['railIndices']['left'][:B['rootStationCount']]]
 assert np.array_equal(a,b);assert np.array_equal(weights(a)[1],weights(b)[1]);pairs.append(len(a))
rearPairs=[]
for i in range(7,14):
 A=d['results'][i];B=d['results'][i+1];n=A.get('requiredStationCount',A['rootStationCount']);a=np.array(A['mesh']['P'],np.float32)[A['mesh']['railIndices']['right'][:n]];b=np.array(B['mesh']['P'],np.float32)[B['mesh']['railIndices']['left'][:n]]
 assert np.array_equal(a,b);assert np.array_equal(weights(a)[1],weights(b)[1]);rearPairs.append(len(a))
outrec={'extendedRearPairs7Exact':rearPairs,'headBodySHA256':sha(base),'hairGuideGeometrySHA256':sha(meshfile),'candidateSHA256':sha(out),'parts':rec,'hairTriangles':sum(x['triangles']for x in rec),'activeTriangles':sum(len(x.triangles)for x in p),'activeParts':len(p),'activeVertices':sum(len(x.points)for x in p),'existingHeadBodyP_IExact':True,'existingClipSkinPrefixExact':True,'commonCrownPairs15Exact':pairs,'rootWeightOwner':'same physical rest-coordinate field across every paired seam; lower ends blend toward chest. No dynamic hair-chain animation added. Native head-turn and body clips tested later.','wallSeconds':time.monotonic()-T}
out.with_suffix('.receipt.json').write_text(json.dumps(outrec,indent=2)+'\n');print(json.dumps({k:v for k,v in outrec.items()if k!='parts'},indent=2))
