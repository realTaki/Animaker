"""One actual CC0 native single outer band, matched five source station rows; source full native context retained."""
from pathlib import Path
import sys,json,hashlib,struct,time,itertools,copy
import numpy as np
D=Path(__file__).resolve().parent;O=Path('${ANIMAKE_Q9_E3_ORIGINAL_STUDY}');C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(O));sys.path.insert(0,str(C/'base/qa'))
from source_native import skin_matrices,deform,POSES
from posed_glb import PosedGLB,KIND,WIDTH
SRC=O/'private/source.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(SRC)=='2071fddcc063f2b159c6b6f2ed33adf40205a5aec94983eb0d443ecb6db7451c'
s=np.load(D/'private-akane-distal-grid.npz');z=np.load(O/'private/native-evaluator-source.npz');grid=s['native_local_grid'];quad=s['original_quad_ids'];rig=(z['bones'],z['bind'],z['parent'])
g={k:z['C_armcover_'+k]for k in ['P','F','J','W','UV','N','ids','source_tri_ids']};F=g['F'];qids=g['source_tri_ids']//2
n=np.load(O/'private/source-rawmap.npz');rmap=n['C_armcover_raw'];rawF=n['C_armcover_split_faces'];assert np.array_equal(rmap[rawF],F)
selected=np.isin(qids,quad.ravel());assert selected.sum()==512
M=skin_matrices(rig,POSES['Bend60']);train=[g['P'][grid],deform(g,M)[grid]]
def interp(p,stations):
 o=p.copy()
 for lo,hi in zip(stations,stations[1:]):
  for i in range(lo+1,hi):
   t=(i-lo)/(hi-lo);o[i]=(1-t)*p[lo]+t*p[hi]
 return o
def cost(st):
 return float(np.mean([np.mean(np.sum((interp(p,st)-p)**2,axis=2)) for p in train]))
m=PosedGLB(SRC);node,_,name,pr=next(x for x in m.surfaces()if x[2]=='C_armcover/0');attrs=pr['attributes'];assert not pr.get('targets')
# Actual source physical triangle directed fan orientation is identical for every cell:
# (corner2,3,0) and (2,0,1), corners ordered [lo a, lo a+1, hi a+1, hi a].
def cell(i,j):
 k=int(quad[i,j]);ids=np.flatnonzero(qids==k);assert len(ids)==2
 angles=[j,(j+1)%32];v=np.asarray([grid[i,angles[0]],grid[i,angles[1]],grid[i+1,angles[1]],grid[i+1,angles[0]]])
 assert np.array_equal(F[ids],v[np.array([[2,3,0],[2,0,1]])])
 raw={}
 for k in v:
  rr=np.unique(rawF[ids][F[ids]==k]);assert len(rr)==1;raw[int(k)]=int(rr[0])
 return ids,raw
cs={(i,j):cell(i,j)for i in range(8)for j in range(32)}
def readraw():
 b=SRC.read_bytes();n=struct.unpack_from('<I',b,12)[0];doc=json.loads(b[20:20+n]);return doc,b[28+n:]
def raw_attr(a):
 d=m.doc['accessors'][a];return m._raw(d['bufferView'],d.get('byteOffset',0),d['count'],KIND[d['componentType']],WIDTH[d['type']])
def extract(st):
 newF=[];newR=[];support=[];exact_ids=[]
 for lo,hi in zip(st,st[1:]):
  for j in range(32):
   b=(j+1)%32;v=[int(grid[lo,j]),int(grid[lo,b]),int(grid[hi,b]),int(grid[hi,j])]
   ll=cs[lo,j][1];hh=cs[hi-1,j][1];rv=[ll[v[0]],ll[v[1]],hh[v[2]],hh[v[3]]]
   pat=np.array([[2,3,0],[2,0,1]])
   ff=np.asarray(v)[pat];rr=np.asarray(rv)[pat];assert np.array_equal(rmap[rr],ff)
   support0=sorted({int(k)for z0 in range(lo,hi)for k in cs[z0,j][0]})
   for k in range(2):
    newF.append(ff[k]);newR.append(rr[k]);support.append(support0)
    exact_ids.append(int(cs[lo,j][0][k])if hi-lo==1 else -1)
 patchF=np.asarray(newF);patchR=np.asarray(newR);assert len(patchF)==256
 # Preserve all untouched original raw corners, directed full native source faces,
 # exact source material UV/chart seam attributes and exact64 boundary positions.
 untouched=np.flatnonzero(~selected);totalF=np.vstack([F[untouched],patchF]);totalR=np.vstack([rawF[untouched],patchR]);assert np.array_equal(rmap[totalR],totalF)
 srcids=np.r_[untouched,exact_ids];line=[ [int(i)]for i in untouched]+support
 used=np.unique(totalR);mp=np.full(len(rmap),-1,int);mp[used]=np.arange(len(used));newraw=mp[totalR].astype('<u2')
 def top(F):
  E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);e,iv,n=np.unique(np.sort(E,axis=1),axis=0,return_inverse=True,return_counts=True);sg=np.bincount(iv,weights=np.where(E[:,0]<E[:,1],1,-1));return {'V':len(np.unique(F)),'T':len(F),'Euler':int(len(np.unique(F))-len(e)+len(F)),'boundary':int((n==1).sum()),'bad':int(((n==2)&(sg!=0)).sum()),'nonmanifold':int((n>2).sum())},e[n==1]
 t0,e0=top(F);t1,e1=top(totalF);patch0,edges0=top(F[selected]);patch1,edges1=top(patchF)
 assert t1['Euler']==t0['Euler'] and t1['boundary']==t0['boundary']==0 and t1['bad']==t1['nonmanifold']==0 and np.array_equal(edges0,edges1) and len(edges1)==64 and patch1['Euler']==0
 # Verify exact raw per-face source rim corners of new cells at both external rings.
 for j in range(32):
  ja=(j+1)%32
  for i,row in [(0,0),(7,8)]:
   old=cs[i,j][1];new=np.unique(patchR[np.isin(patchF,grid[row,[j,ja]])]);# raw source row and exact old cell attribute identity
   assert old[int(grid[row,j])] in new and old[int(grid[row,ja])] in new
 return totalF,totalR,used,newraw,srcids,line,patch1,t1
def export(arm,used,newI):
 doc,oldbin=readraw();buffer=bytearray(oldbin);p=doc['meshes'][doc['nodes'][node]['mesh']]['primitives'][0];oldattrs=copy.deepcopy(p['attributes']);oldindex=p['indices']
 def append(x,old=None,typ=None,component=None,target=None):
  buffer.extend(b'\0'*(-len(buffer)%4));o=len(buffer);buffer.extend(np.ascontiguousarray(x).tobytes());v={'buffer':0,'byteOffset':o,'byteLength':x.nbytes}
  if target:v['target']=target
  vi=len(doc['bufferViews']);doc['bufferViews'].append(v);a=copy.deepcopy(old)if old else{'type':typ,'componentType':component}
  a.update(bufferView=vi,count=len(x));a.pop('byteOffset',None);a.pop('sparse',None)
  if 'min'in a or old is None:
   r=x.reshape(len(x),-1);a.update(min=r.min(0).tolist(),max=r.max(0).tolist())
  ai=len(doc['accessors']);doc['accessors'].append(a);return ai
 aa={k:append(raw_attr(i)[used],doc['accessors'][i],target=34962)for k,i in oldattrs.items()};ii=append(newI.ravel().reshape(-1,1),typ='SCALAR',component=5123,target=34963);p['attributes']=aa;p['indices']=ii
 doc['buffers'][0]['byteLength']=len(buffer);j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buffer+=b'\0'*(-len(buffer)%4);total=12+8+len(j)+8+len(buffer);path=D/f'private-{arm}.glb';path.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buffer),b'BIN\0')+buffer)
 gg=PosedGLB(path);assert bytes(gg.file.bin[:len(oldbin)])==oldbin
 for n,i in oldattrs.items():
  ac=gg.doc['accessors'][aa[n]];xx=gg._raw(ac['bufferView'],ac.get('byteOffset',0),ac['count'],KIND[ac['componentType']],WIDTH[ac['type']]);assert np.array_equal(xx,raw_attr(i)[used])
 assert np.array_equal(gg.array(ii).ravel().reshape(-1,3),newI)
 d0,_=readraw();cur=copy.deepcopy(gg.doc);pp=cur['meshes'][cur['nodes'][node]['mesh']]['primitives'][0];pp['attributes']=oldattrs;pp['indices']=oldindex;cur['accessors']=cur['accessors'][:len(d0['accessors'])];cur['bufferViews']=cur['bufferViews'][:len(d0['bufferViews'])];cur['buffers']=d0['buffers'];assert cur==d0
 return {'candidate_SHA256':sha(path),'compact_actual_native_rawV':len(used),'actual_native_full_sleeve_T':len(newI),'all_retained_raw_source_attribute_bits_exact':True,'native_original_attributes':list(oldattrs),'original_native_BIN_prefix_bytes':len(oldbin),'other_original_native_mesh_skin_rig_material_clip_document_exact':True}
choices=[(cost((0,*x,8)),(0,*x,8))for x in itertools.combinations(range(1,8),3)];assert len(choices)==35
rosters={'A':(0,2,4,6,8),'B':min(choices)[1]};out={}
for a,st in rosters.items():
 tick=time.monotonic();f,r,used,newI,ids,line,patch,total=extract(st);rec=export(a,used,newI)
 np.savez_compressed(D/f'private-{a}-map.npz',full_physical_F=f,used_raw=used,newI=newI,source_exact_face_ids=ids,stations=np.asarray(st));(D/f'private-{a}-source-face-support.json').write_text(json.dumps(line,separators=(',',':'))+'\n')
 out[a]={**rec,'stations':list(st),'actual_same_budget_patch_T':patch['T'],'actual_same_budget_patch_physical_topo':patch,'full_original_sleeve_preserved_topology':total,'exact_root_cuff_boundary_native_64_positions_and_raw_corners':True,'actual_train_rest_peak_mean_squared_error_mm2':cost(st)*1e6,'seconds':time.monotonic()-tick}
 print(a,out[a],flush=True)
(D/'build-receipt.json').write_text(json.dumps({'fixed_35_row_choices':len(choices),'selection_metric':'mean source rest+actual Bend60 peak true same native row correspondence squared residual; complete known source geometry, not RGB','arms':out},indent=2)+'\n')
