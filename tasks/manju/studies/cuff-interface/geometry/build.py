from pathlib import Path
import sys,json,hashlib,struct,time,collections,copy
import numpy as np
repo,source,wd=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(source)=='4856b3e338cf88574ab98c35c82266bf6e4946ac28cec4c4214ba92da4c09be0'
m=PosedGLB(source);doc=copy.deepcopy(m.doc);buf=bytearray(m.file.bin);t0=time.monotonic();pre=json.loads((wd/'preflight-retained.json').read_text())
def raw(name):
 ni,_,_,p=next(x for x in m.surfaces()if x[2]==name);A={k:m.array(v)for k,v in p['attributes'].items()};return ni,p,A,m.triangles(name,p)
def boundary(F):
 e=collections.defaultdict(list)
 for f in F:
  for a,b in zip(f,np.roll(f,-1)):e[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
 return [x[0]for x in e.values()if len(x)==1]
def append(a,typ,ct,target,minmax=False):
 a=np.ascontiguousarray(a);buf.extend(b'\0'*((-len(buf))%4));off=len(buf);buf.extend(a.tobytes());vi=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':a.nbytes,'target':target})
 ai=len(doc['accessors']);v={'bufferView':vi,'componentType':ct,'count':len(a),'type':typ}
 if minmax:v.update(min=a.min(0).astype(float).tolist(),max=a.max(0).astype(float).tolist())
 doc['accessors'].append(v);return ai
records=[]
for side in ['L','R']:
 sleeve='blouse.sleeve.'+side+'/0';cuff='sleeve.cuff.'+side+'/0';ni,p,A,F=raw(sleeve);_,_,B,G=raw(cuff)
 assert len(A['POSITION'])==160 and len(F)==280 and len(B['POSITION'])==72
 keep=(F<140).all(1);F0=F[keep];assert keep.sum()==240 and sum(~keep)==40
 oldEdge=boundary(F0);cuffEdge=boundary(G);s0=np.arange(120,140);n=pre['restPhase'][side];k=n['cuffStartIndex'];c0=np.roll(np.arange(18),-k)
 assert all((int(a),int(b))in oldEdge for a,b in zip(s0,np.roll(s0,-1)))
 assert all((int(b),int(a))in cuffEdge for a,b in zip(c0,np.roll(c0,-1)))
 aa=np.r_[n['sleevePhaseRad'],n['sleevePhaseRad'][0]+2*np.pi];bb=np.r_[n['cuffPhaseRad'],n['cuffPhaseRad'][0]+2*np.pi];hi=np.arange(140,158)
 # Actual same directed angular order; fixed data-derived zipper rather than matching arbitrary point nearest-neighbor.
 i=j=0;faces=[]
 while i<20 or j<18:
  a=s0[i%20];b=hi[j%18]
  if i<20 and(j==18 or aa[i+1]<=bb[j+1]):
   faces.append([a,b,s0[(i+1)%20]]);i+=1
  else:
   faces.append([a,b,hi[(j+1)%18]]);j+=1
 F2=np.vstack([F0,np.array(faces,int)]);assert len(faces)==38 and len(F2)==278
 at={}
 for a in A:
  assert a in B
  at[a]=np.concatenate([A[a][:140],B[a][c0]],axis=0)
 assert all(np.array_equal(at[a][:140],A[a][:140])and np.array_equal(at[a][140:],B[a][c0]) for a in A)
 # Preserve original source stored normals incl cuff seam, native source no textures on these two materials.
 pr=doc['meshes'][doc['nodes'][ni]['mesh']]['primitives'][0]
 for a,v in at.items():
  ty,ct,dtype={'POSITION':('VEC3',5126,'<f4'),'NORMAL':('VEC3',5126,'<f4'),'TEXCOORD_0':('VEC2',5126,'<f4'),'JOINTS_0':('VEC4',5123,'<u2'),'WEIGHTS_0':('VEC4',5126,'<f4'),'COLOR_0':('VEC3',5126,'<f4')}[a]
  pr['attributes'][a]=append(v.astype(dtype),ty,ct,34962,a=='POSITION')
 pr['indices']=append(F2.astype('<u4').reshape(-1),'SCALAR',5125,34963)
 # topological directed boundary join exactly preserved. Sleeve proximal and cuff distal remain true openings.
 combined=np.vstack([F2,G+158]);remap=np.arange(158+72);remap[158+c0]=hi;fn=remap[combined];bd=boundary(fn);assert len(bd)==38
 records.append({'side':side,'sleeve':sleeve,'cuff':cuff,'oldT':len(F),'newT':len(F2),'originalRetainedT':len(F0),'originalRetainedRows':140,'newRows':158,'newCuffRows':c0.tolist(),'newExactSleeveSeamRows':hi.tolist(),'weldedSleeveCuffBoundaryEdgeCount':len(bd),'oldRemovedTerminalOnlyT':40,'newTrueTaperStripT':38,'actualNativeSeamAllP_N_UV_J_WExact':True})
while len(buf)%4:buf.extend(b'\0')
doc['buffers'][0]['byteLength']=len(buf);j=json.dumps(doc,separators=(',',':')).encode()
while len(j)%4:j+=b' '
out=struct.pack('<4sII',b'glTF',2,28+len(j)+len(buf))+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf
(wd/'candidate.glb').write_bytes(out)
r={'sourceSHA':sha(source),'candidateSHA':sha(wd/'candidate.glb'),'records':records,'actualFullNativeT':51630,'seconds':time.monotonic()-t0}
(wd/'build.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
