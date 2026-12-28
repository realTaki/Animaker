"""Read-only binary FBX archive inventory; no code/texture execution or full extraction.
Relevant standard object arrays are decoded with explicit limits.
"""
from pathlib import Path
from dataclasses import dataclass
import struct,zlib,hashlib,zipfile,json,os,stat,collections,sys
import numpy as np
D=Path(os.environ.get('ANIMAKE_DONOR_WORK', Path(__file__).resolve().parent)).resolve()
EXPECTED='c4ec2093659a75ca0c69ff18bed15ccd5f9d1a87136eded2d6c47bed63321c0a'
Z=D/'private/SiroinoSotai_1.0.zip'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def text(s):
 return s.decode('utf-8','replace').split('\x00\x01')[0] if isinstance(s,bytes)else str(s)
@dataclass
class Node:
 name:str
 props:list
 kids:list
 def first(self,k):return next((n for n in self.kids if n.name==k),None)
 def value(self,k,default=None):
  n=self.first(k);return n.props[0]if n and n.props else default
class FBX:
 def __init__(self,raw):
  self.r=raw;assert raw[:23]==b'Kaydara FBX Binary  \x00\x1a\x00','Not binary FBX'
  self.ver=struct.unpack_from('<I',raw,23)[0];self.hdr='<QQQB'if self.ver>=7500 else'<IIIB';self.hs=struct.calcsize(self.hdr)
  self.roots=[];i=27
  while i+self.hs<=len(raw):
   e,n,p,k=struct.unpack_from(self.hdr,raw,i)
   if not e:break
   if not(i+self.hs+k<=e<=len(raw)):raise ValueError('bad root span')
   name=raw[i+self.hs:i+self.hs+k].decode()
   if name in ('Objects','Connections','GlobalSettings','Takes','Definitions'):
    a,nxt=self.node(i);assert nxt==e;self.roots.append(a)
   i=e
 def prop(self,i,end):
  r=self.r;t=chr(r[i]);i+=1;f={'Y':'<h','C':'<?','I':'<i','F':'<f','D':'<d','L':'<q'}
  if t in f:
   n=struct.calcsize(f[t]);v=struct.unpack_from(f[t],r,i)[0];return v,i+n
  if t in ('S','R'):
   n=struct.unpack_from('<I',r,i)[0];i+=4;assert i+n<=end
   if t=='S':return r[i:i+n],i+n
   return {'binaryBytes':n},i+n
  if t in ('f','d','l','i','b','c'):
   n,encoding,encn=struct.unpack_from('<III',r,i);i+=12;assert i+encn<=end
   dt=np.dtype({'f':'<f4','d':'<f8','l':'<i8','i':'<i4','b':'u1','c':'u1'}[t]);size=n*dt.itemsize
   if size>96*2**20:raise ValueError('Array exceeds bounded inspection size')
   data=r[i:i+encn]
   if encoding==1:
    dec=zlib.decompressobj();data=dec.decompress(data,size+1);assert dec.eof and len(data)==size
   elif encoding!=0:raise ValueError('unknown array encoding')
   assert len(data)==size
   return np.frombuffer(data,dtype=dt),i+encn
  raise ValueError('unknown FBX property '+t)
 def node(self,i,depth=0):
  if depth>64:raise ValueError('FBX nested too deeply')
  r=self.r;e,n,p,k=struct.unpack_from(self.hdr,r,i);assert e!=0 and e<=len(r) and i+self.hs+k+p<=e
  name=r[i+self.hs:i+self.hs+k].decode('utf8','replace');i+=self.hs+k;end=i+p;props=[]
  # Ignore embedded Video/Content blobs, don't decode executable/texture content.
  for j in range(n):
   v,i=self.prop(i,end);props.append(v)
  assert i==end;ch=[]
  while i+self.hs<=e:
   ne,_,_,_=struct.unpack_from(self.hdr,r,i)
   if ne==0:i+=self.hs;break
   a,i=self.node(i,depth+1);ch.append(a)
  if i!=e:raise ValueError(f'node mismatch {name} {i} {e}')
  return Node(name,props,ch),e
 def tree(self,k):return next((n for n in self.roots if n.name==k),Node(k,[],[]))
def properties(node):
 if node is None:return {}
 p=node.first('Properties70');return {text(x.props[0]):[text(v)if isinstance(v,bytes)else v for v in x.props[4:]]for x in p.kids if x.name=='P'and len(x.props)>=4} if p else {}
def polies(pi):
 end=np.flatnonzero(pi<0);assert len(end)and end[-1]==len(pi)-1
 ar=pi.astype(np.int64);ar[ar<0]=-ar[ar<0]-1
 start=np.r_[0,end[:-1]+1];return [ar[i:j+1]for i,j in zip(start,end)]
def boundaries(F,P,up):
 edges=collections.Counter(tuple(sorted((int(a),int(b))))for f in F for a,b in zip(f,np.roll(f,-1)))
 e=[k for k,v in edges.items()if v==1];Adj=collections.defaultdict(set)
 for a,b in e:Adj[a].add(b);Adj[b].add(a)
 seen=set();parts=[]
 for i in Adj:
  if i in seen:continue
  todo=[i];seen.add(i);comp=[]
  while todo:
   a=todo.pop();comp.append(a)
   for b in Adj[a]:
    if b not in seen:seen.add(b);todo.append(b)
  pp=P[comp];parts.append({'vertices':len(comp),'closed_cycle':all(len(Adj[k])==2 for k in comp),'bounds':np.array([pp.min(0),pp.max(0)]).tolist(),'center':pp.mean(0).tolist(),'up_fraction':float((pp.mean(0)[up]-P[:,up].min())/max(np.ptp(P[:,up]),1e-15))})
 return {'boundary_edges':len(e),'nonmanifold_edges':sum(v>2 for v in edges.values()),'boundary_components':sorted(parts,key=lambda x:-x['up_fraction'])}
def inspect(raw,label,save_geo=False):
 f=FBX(raw);obs=f.tree('Objects').kids;con=f.tree('Connections').kids
 settings=properties(f.tree('GlobalSettings'));up=int(settings.get('UpAxis',[1])[0]);assert up in (0,1,2)
 objs={int(x.props[0]):x for x in obs if x.props and isinstance(x.props[0],int)}
 ids={i:{'type':x.name,'name':text(x.props[1])if len(x.props)>1 else'', 'subtype':text(x.props[2])if len(x.props)>2 else''}for i,x in objs.items()}
 out=collections.defaultdict(list);inc=collections.defaultdict(list)
 for x in con:
  if x.name=='C'and len(x.props)>=3:
   t,a,b=text(x.props[0]),x.props[1],x.props[2]
   if isinstance(a,int)and isinstance(b,int):out[a].append((b,t));inc[b].append((a,t))
 def rel(i,typ,sub=None,dir='out'):
  s=out if dir=='out' else inc
  return [(k,ids[k]['name'])for k,t in s[i]if k in ids and ids[k]['type']==typ and (sub is None or ids[k]['subtype']==sub)]
 geo=[];arrays={};materials=[]
 for i,x in objs.items():
  o=ids[i]
  if o['type']=='Geometry'and o['subtype']=='Mesh':
   P=x.value('Vertices').reshape(-1,3);I=x.value('PolygonVertexIndex');F=polies(I);assert len(P)>0 and min(np.min(q)for q in F)>=0 and max(np.max(q)for q in F)<len(P)
   sizes=collections.Counter(map(len,F));tt=sum(len(q)-2 for q in F);models=rel(i,'Model')
   uv=[]
   for l in [v for v in x.kids if v.name=='LayerElementUV']:
    U=l.value('UV');Ind=l.value('UVIndex')
    uv.append({'name':text(l.value('Name',b'')),'mapping':text(l.value('MappingInformationType',b'')),'reference':text(l.value('ReferenceInformationType',b'')),'coords':int(len(U)//2)if U is not None else 0,'indices':len(Ind)if Ind is not None else 0})
   normal=[]
   for l in [v for v in x.kids if v.name=='LayerElementNormal']:
    A=l.value('Normals');B=l.value('NormalsIndex')
    normal.append({'mapping':text(l.value('MappingInformationType',b'')),'reference':text(l.value('ReferenceInformationType',b'')),'coords':int(len(A)//3)if A is not None else 0,'indices':len(B)if B is not None else 0})
   mat=[]
   for l in [v for v in x.kids if v.name=='LayerElementMaterial']:
    A=l.value('Materials');mat.append({'mapping':text(l.value('MappingInformationType',b'')),'reference':text(l.value('ReferenceInformationType',b'')),'slots':np.unique(A).tolist()if A is not None else []})
   skeletal=[]
   for skin,sn in rel(i,'Deformer','Skin','in'):
    cs=[]
    for cl,cn in rel(skin,'Deformer','Cluster','in'):
     a=objs[cl];inds=a.value('Indexes');ws=a.value('Weights');jb=rel(cl,'Model',dir='in');cs.append({'cluster':cn,'joint':[n for _,n in jb],'affected_vertices':len(inds)if inds is not None else 0,'weight_sum':float(ws.sum())if ws is not None else 0.})
     if inds is not None and ws is not None:assert len(inds)==len(ws)and np.max(inds,initial=-1)<len(P)
    skeletal.append({'skin':sn,'clusters':len(cs),'cluster_members':cs})
   morph=[]
   for b,bs in rel(i,'Deformer','BlendShape','in'):
    chans=[]
    for c,cn in rel(b,'Deformer','BlendShapeChannel','in'):
     targets=[]
     for sh,shn in rel(c,'Geometry','Shape','in'):
      ss=objs[sh];ix=ss.value('Indexes');pts=ss.value('Vertices')
      targets.append({'name':shn,'indexed_deltas':len(ix)if ix is not None else 0,'position_deltas':len(pts)//3 if pts is not None else 0})
     chans.append({'name':cn,'targets':targets})
    morph.append({'blendshape':bs,'count':len(chans),'channels':chans})
   bounds=np.array([P.min(0),P.max(0)]);r={'id':i,'name':o['name'],'model_names':[n for _,n in models],'vertices':len(P),'polygons':len(F),'triangles':tt,'polygon_histogram':dict(sizes),'bounds':bounds.tolist(),'topology':boundaries(F,P,up),'UV':uv,'normals':normal,'material_layers':mat,'model_materials':[(n,[t for _,t in rel(k,'Material',dir='in')])for k,n in models],'skins':skeletal,'morphs':morph}
   geo.append(r)
   # Preserve only local arrays needed for a neutral actual source snapshot (private temporary).
   if save_geo:
    T=np.array([[q[0],q[j],q[j+1]]for q in F for j in range(1,len(q)-1)],int)
    arrays[str(i)+'_P']=P;arrays[str(i)+'_F']=T
  elif o['type']=='Material':materials.append({'name':o['name'],'linked_textures':[n for _,n in rel(i,'Texture',dir='in')]})
 models=[{**v,'parent':[ids[k]['name']for k,t in out[i]if k in ids and ids[k]['type']=='Model'],'transform':{k:a for k,a in properties(objs[i]).items()if k in ['Lcl Translation','Lcl Rotation','Lcl Scaling','GeometricTranslation','GeometricRotation','GeometricScaling','PreRotation','PostRotation']}}for i,v in ids.items()if v['type']=='Model']
 r={'file':label,'fbx_version':f.ver,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'axes':{k:settings.get(k)for k in ['UpAxis','UpAxisSign','FrontAxis','FrontAxisSign','CoordAxis','CoordAxisSign','UnitScaleFactor','OriginalUnitScaleFactor']},'mesh_geometries':geo,'triangle_sum':sum(x['triangles']for x in geo),'mesh_count':len(geo),'materials':materials,'model_count':len(models),'models':models,'bone_models':[x for x in models if x['subtype']in ('LimbNode','Root')],'shape_geometries':sum(x['type']=='Geometry'and x['subtype']=='Shape'for x in ids.values()),'animation_stack_names':[x['name']for x in ids.values()if x['type']=='AnimationStack']}
 return r,arrays
def main():
 assert Z.stat().st_size==202144789 and sha(Z)==EXPECTED,'archive bytes/hash mismatch'
 with zipfile.ZipFile(Z)as z:
  seen=set();inventory=[]
  for p in z.infolist():
   k=Path(p.filename)
   assert not k.is_absolute() and '..'not in k.parts and '\\'not in p.filename and p.filename not in seen and not stat.S_ISLNK(p.external_attr>>16),'unsafe archive entry'
   seen.add(p.filename)
   inventory.append({'name':p.filename,'bytes':p.file_size,'compressed_bytes':p.compress_size,'crc':format(p.CRC,'08x')})
  (D/'archive-inventory.json').write_text(json.dumps({'archiveSHA256':EXPECTED,'entries':inventory},indent=2,ensure_ascii=False))
  print('archive safe layout',len(inventory),'entries',flush=True)
  fs=[p for p in z.infolist()if p.filename.lower().endswith('.fbx')]
  for p in fs:
   if p.file_size>96*2**20:print('skip huge FBX',p.filename,p.file_size,flush=True);continue
   raw=z.read(p);name=Path(p.filename).stem;print('inspect',p.filename,p.file_size,flush=True)
   if not raw.startswith(b'Kaydara FBX Binary'):print('ASCII or unsupported',p.filename,flush=True);continue
   r,arr=inspect(raw,p.filename,save_geo=True)
   out=D/'private'/('geometry-'+str(len(r['mesh_geometries']))+'-'+name.replace(' ','_')+'.npz');np.savez_compressed(out,**arr)
   r['private_snapshot_arrays']=out.name
   (D/('receipt-'+name.replace(' ','_')+'.json')).write_text(json.dumps(r,ensure_ascii=False,indent=2))
   print(p.filename,r['triangle_sum'],r['mesh_count'],'bones',len(r['bone_models']),'shape geometries',r['shape_geometries'],flush=True)
if __name__=='__main__':main()
