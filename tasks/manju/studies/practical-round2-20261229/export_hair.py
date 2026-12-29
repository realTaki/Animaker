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
# Source RGB actual medians/p95 highlights from f0,f43,f85,f130;
# one authored fixed pigment atlas, unique padded charts per physical lock.
from PIL import Image
import io
pal=json.loads((D/'source-palette-and-profile.json').read_text());tw,th,pad=128,256,4;cols=8;rows=4
atlas=np.zeros((rows*th,cols*tw,3),np.uint8);layout=[]
for k,l in enumerate(d['results']):
 mm=l['mesh'];P=np.array(mm['P']);C=np.array([P[q].mean(0)for q in mm['rings']]);t=np.asarray(l['gridRows'])
 Hh,Ww=th-2*pad,tw-2*pad;yy,xx=np.mgrid[:Hh,:Ww];u=xx/max(Ww-1,1);v=yy/max(Hh-1,1)
 yw=np.interp(v,t,C[:,1]);isPink=l['category']=='under-pink'
 if isPink:
  a=np.array(pal['pinkHair']);b=np.array(pal['pinkShadow']);w=.30+.24*(1-np.sin(np.pi*np.clip(u/.555,0,1)))
  img=(1-w[:,:,None])*a+w[:,:,None]*b
  img+=np.clip((v-.70)/.30,0,1)[:,:,None]*[6,4,5]
 else:
  baseColor=np.array(pal['darkHair']);img=np.tile(baseColor,(Hh,Ww,1)).astype(float)
  # True front roof u0..5/9; intentionally same shared-edge base, local
  # fixed form tint within the leaf (geometry/clay separate).
  f=np.sin(np.pi*np.clip(u/.55555556,0,1));bk=np.sin(np.pi*np.clip((u-.55555556)/.44444444,0,1))
  img+=f[:,:,None]*[3,2,3]-bk[:,:,None]*[6,5,6]
  if l['category'].startswith('crown'):
   # Actual source soft lavender irregular short horizontal strokes around
   # raw y145-159 (world ~1.55m); distinct leaf UV patches, no copied pixels.
   u0=.18+.065*np.sin(2.3*k);y0=1.551+.0045*np.cos(1.7*k)
   dist=abs(yw-(y0+.010*(u-u0)+.002*np.sin(22*u+1.3*k)))
   width=.064+.021*np.cos(1.21*k)
   stroke=np.clip((.0060-dist)/.0014,0,1)*np.clip((width-abs(u-u0))/.011,0,1)
   u1=u0+.115;y1=y0+.004*np.sin(k+1)
   d1=abs(yw-y1-.006*(u-u1));stroke2=.75*np.clip((.0037-d1)/.0011,0,1)*np.clip((.035-abs(u-u1))/.009,0,1)
   edge=np.clip(u/.045,0,1)*np.clip((.55555556-u)/.045,0,1)
   m=np.clip((stroke+stroke2)*edge,0,1)
   hi=np.array(pal['darkHairObservedHighlight'])
   img=(1-m[:,:,None])*img+m[:,:,None]*hi
 # Padded charts remain disjoint. Margins replicate exact chart edges.
 tile=np.pad(np.clip(img+.5,0,255).astype(np.uint8),((pad,pad),(pad,pad),(0,0)),mode='edge')
 ox=(k%cols)*tw;oy=(k//cols)*th;atlas[oy:oy+th,ox:ox+tw]=tile
 layout.append({'name':l['name'],'cell':[int(k%cols),int(k//cols)],'interior':[ox+pad,oy+pad,ox+tw-pad,oy+th-pad]})
atlasPath=out.with_suffix('.hair-atlas.png');Image.fromarray(atlas).save(atlasPath,optimize=True);atlasRaw=atlasPath.read_bytes()
buf.extend(b'\0'*(-len(buf)%4));o=len(buf);buf.extend(atlasRaw);bv=len(doc['bufferViews']);doc['bufferViews'].append(dict(buffer=0,byteOffset=o,byteLength=len(atlasRaw)))
im=len(doc.setdefault('images',[]));doc['images'].append(dict(bufferView=bv,mimeType='image/png',name='Manju measured fixed hair pigment atlas'))
ss=len(doc.setdefault('samplers',[]));doc['samplers'].append(dict(magFilter=9729,minFilter=9987,wrapS=33071,wrapT=33071))
tex=len(doc.setdefault('textures',[]));doc['textures'].append(dict(sampler=ss,source=im))
mi=len(doc['materials']);doc['materials'].append(dict(name='Manju source-observed fixed hair pigment atlas',pbrMetallicRoughness=dict(baseColorFactor=[1,1,1,1],baseColorTexture={'index':tex},roughnessFactor=.94,metallicFactor=0),extensions={'KHR_materials_unlit':{}},doubleSided=False))
if 'KHR_materials_unlit' not in doc.setdefault('extensionsUsed',[]):doc['extensionsUsed'].append('KHR_materials_unlit')
def weights(p):
 y=p[:,1];k=np.clip((y-1.17)/.25,0,1);k=k*k*(3-2*k)
 h=.24+.76*k;ch=(1-h)*.65;ne=1-h-ch
 return np.tile([5,4,3,0],(len(p),1)),np.c_[h,ne,ch,np.zeros(len(p))]
def normal(p,f):
 n=np.zeros_like(p);q=p[f];a=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for k in range(3):np.add.at(n,f[:,k],a)
 n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-20);return n
# Compute actual front/back geometric corner islands for every independent
# closed solid. Shared crown/extended rear front seams receive area-weighted
# shared normal only across exactly coincident required physical rail rows.
def normal_islands(mm):
 P=np.array(mm['P'],float);F=np.array(mm['F'],int);rr=mm['rings'];jrow=np.full(len(P),-1,int);ks=np.full(len(P),-1,int)
 for k,r0 in enumerate(rr):
  for j,v in enumerate(r0):
   if len(r0)>1:jrow[v]=j
   ks[v]=k
 front=np.all((jrow[F]>=0)&(jrow[F]<=5)|(jrow[F]==-1),axis=1)
 n=np.zeros((2,len(P),3));q=P[F];face=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
 for side in [0,1]:
  take=front==(side==0)
  for k in range(3):np.add.at(n[side],F[take,k],face[take])
 return P,F,front,n,ks,jrow
allGeom=[];shared={};sharedKeys={}
for li,l in enumerate(d['results']):
 g=normal_islands(l['mesh']);allGeom.append(g);P,F,front,n,ks,jrow=g
 if not l['category'].startswith('crown'):continue
 for which in ('left','right'):
  ids=l['mesh']['railIndices'][which][:l.get('requiredStationCount',l['rootStationCount'])]
  for v in ids:
   key=tuple(P[v].astype(np.float32).tolist());sharedKeys[li,int(v)]=key
   # Common apex can occur in both rails of one lock; count a lock's same
   # physical vertex only once in shared normal accumulator.
 for v in sorted({x[1]for x in sharedKeys if x[0]==li}):
  key=sharedKeys[li,v];shared.setdefault(key,np.zeros(3));shared[key]+=n[0,v]
for key,v in shared.items():shared[key]=v/max(np.linalg.norm(v),1e-20)
rec=[]
for i,l in enumerate(d['results']):
 mm=l['mesh'];P,F,front,nIs,ks,jrow=allGeom[i];N=normal(P,F);ring=mm['rings'];U=np.zeros((len(P),2));C=np.zeros((len(P),3));station=np.zeros(len(P),int);all_t=l['gridRows']
 pink=l['category']=='under-pink';baseRGB=np.array([177,86,116])if pink else np.array([61,55,69])
 # Actual source pigment palette inferred from observed purple-charcoal
 # hair and pink inner ends, local roof/rail contrast. Geometry stays fixed.
 for k,rr in enumerate(ring):
  for j,v in enumerate(rr):
   u=j/max(len(rr),1); t=all_t[k];U[v]=[u,t];station[v]=k
   across=.5+.5*np.cos(2*np.pi*(u-.22))
   # Narrow irregular crown shine, not a global opaque ring.
   yy=P[v,1];phase=.004*np.sin(1.3*i)+.002*np.cos(9*u+i)
   band=np.exp(-((yy-(1.535+phase))/.019)**2) if l['category'].startswith('crown')else 0.
   mult=(.88+.12*across) if pink else (.94+.06*across)
   c=baseRGB*mult
   c+= (np.array([19,16,19])*band*(.4+.6*across)) if not pink else (np.array([26,16,19])*t)
   # Fine pigment along intentional trough edges, no dark ring at tip.
   if j==0 and len(rr)>1 and k>=l.get('requiredStationCount',0):c*=.92
   C[v]=line(np.clip(c,0,255))
 used=set(v for rr in ring for v in rr)
 for k in set(range(len(P)))-used:
  # explicit true finite end-cap center
  adjacent=ring[0] if P[k,1]>=P[ring[len(ring)//2][0],1]else ring[-1]
  U[k]=[.5,float(U[adjacent[0],1])];C[k]=C[adjacent].mean(0);station[k]=station[adjacent[0]]
 # Physical position identity map; split render normal at true closed
 # side rails, and UV at seam. The actual closed physical P/F stays unchanged.
 pv=[];nv=[];uv=[];cc=[];mapping=[];ii=[];dup={}
 for fi,f in enumerate(F):
  u=U[f,0];ids=[];side=0 if front[fi]else 1;seam=(max(u)-min(u)>.5)
  for v in f:
   v=int(v);wrap=bool(seam and U[v,0]<1e-8 and len(ring[station[v]])>1);key=(v,side,wrap)
   if key not in dup:
    dup[key]=len(pv);pv.append(P[v].tolist());n=nIs[side,v];n=n/max(np.linalg.norm(n),1e-20) if np.linalg.norm(n)>1e-18 else N[v]
    common=sharedKeys.get((i,v))
    if side==0 and common in shared:n=shared[common]
    nv.append(n.tolist())
    uu=np.clip(U[v,0]+int(wrap),0,1);vv=np.clip(U[v,1],0,1);ox=(i%cols)*tw;oy=(i//cols)*th
    uv.append([(ox+pad+.5+uu*(tw-2*pad-1))/(cols*tw),(oy+pad+.5+vv*(th-2*pad-1))/(rows*th)])
    color=C[v]
    if common in shared:
     # Equal fixed pigment at the actual shared front/root rail itself.
     y=P[v,1];band=np.exp(-((y-1.535)/.019)**2);color=line(np.clip(baseRGB*.97+np.array([12,10,12])*band,0,255))
    cc.append([1.,1.,1.]);mapping.append(v)
   ids.append(dup[key])
  ii.append(ids)
 pp=np.array(pv);jj,ww=weights(pp)
 at=dict(POSITION=add(pp,'VEC3',bounds=True,target=34962),NORMAL=add(nv,'VEC3',target=34962),TEXCOORD_0=add(uv,'VEC2',target=34962),COLOR_0=add(cc,'VEC3',target=34962),JOINTS_0=add(jj,'VEC4',5123,target=34962),WEIGHTS_0=add(ww,'VEC4',target=34962))
 prim=dict(attributes=at,material=mi,indices=add(np.array(ii).reshape(-1),'SCALAR',5125,target=34963));name='new-hair.'+l['name'];mesh=len(doc['meshes']);doc['meshes'].append(dict(name=name,primitives=[prim],extras={'physicalVertexMap':mapping,'physicalVertices':len(P),'guideRows':l['gridRows'],'semanticLock':l['name']}))
 n=len(doc['nodes']);doc['nodes'].append(dict(name=name,mesh=mesh,skin=0));scene['nodes'].append(n)
 rec.append(dict(name=name,category=l['category'],nativeVertices=len(pp),physicalVertices=len(P),triangles=len(F),sampleRows=len(ring),denseRows=l['originalRows'],sampleDeviationMM=l['selection']['maxOriginalSampleDeviation']*1000,signedVolumeMM3=mm['signedVolume']*1e9,normalUVSeamDuplicate=len(pp)-len(P)))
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
outrec={'extendedRearPairs7Exact':rearPairs,'headBodySHA256':sha(base),'hairGuideGeometrySHA256':sha(meshfile),'candidateSHA256':sha(out),'parts':rec,'hairTriangles':sum(x['triangles']for x in rec),'activeTriangles':sum(len(x.triangles)for x in p),'activeParts':len(p),'activeVertices':sum(len(x.points)for x in p),'existingHeadBodyP_IExact':True,'existingClipSkinPrefixExact':True,'commonCrownPairs15Exact':pairs,'sharedCrownRenderNormalScope':'Actual geom face area front/back split, shared area-weighted exterior normals only at exact shared crown/rear physical rail positions; geometry unchanged, physical seam/strict assessed separately.','hairAtlasSHA256':sha(atlasPath),'hairAtlasResolution':[int(cols*tw),int(rows*th)],'atlasLayout':layout,'paletteSource':'actual source-only color medians/highlights; authored UV marks, no copied role image pixels; fixed KHR_materials_unlit stock pigment and independent geometry clay.','rootWeightOwner':'same physical rest-coordinate field across every paired seam; lower ends blend toward chest. No dynamic hair-chain animation added. Native head-turn and body clips tested later.','wallSeconds':time.monotonic()-T}
out.with_suffix('.receipt.json').write_text(json.dumps(outrec,indent=2)+'\n');print(json.dumps({k:v for k,v in outrec.items()if k!='parts'},indent=2))
