"""Direct standard glTF geometry/skin/morph/clip trajectory verification.
Matched per actual mesh rest identity, never a per-pose nearest cloud.
Original experimental helper, not upstream implementation."""
import argparse,hashlib,json,struct,time,math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):Path(p).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-15)
DT={5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}
W={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16,'MAT3':9,'MAT2':4}
class GLB:
 def __init__(self,path):
  self.path=Path(path);b=self.path.read_bytes();n=struct.unpack_from('<I',b,12)[0];self.j=json.loads(b[20:20+n]);self.b=b[28+n:];self.cache={}
  self.nodes=self.j['nodes'];self.meshes={n.get('name',f'node{i}'):i for i,n in enumerate(self.nodes) if 'mesh'in n};self.clips={n['name']:n for n in self.j.get('animations',[])};self.parent={c:i for i,n in enumerate(self.nodes) for c in n.get('children',[])}
 def buf(self,i):
  v=self.j['bufferViews'][i];return self.b[v.get('byteOffset',0):v.get('byteOffset',0)+v['byteLength']]
 def arr(self,k):
  if k in self.cache:return self.cache[k]
  a=self.j['accessors'][k];n=W[a['type']];d=np.dtype(DT[a['componentType']])
  if 'bufferView'in a:
   v=self.j['bufferViews'][a['bufferView']];ar=np.ndarray((a['count'],n),dtype=d,buffer=self.b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',n*d.itemsize),d.itemsize)).copy()
  else:ar=np.zeros((a['count'],n),d)
  if 'sparse'in a:
   q=a['sparse'];i=q['indices'];iw=np.frombuffer(self.buf(i['bufferView']),dtype=DT[i['componentType']],count=q['count'],offset=i.get('byteOffset',0));v=q['values'];r=np.frombuffer(self.buf(v['bufferView']),dtype=d,count=q['count']*n,offset=v.get('byteOffset',0)).reshape(-1,n);ar[iw]=r
  if a.get('normalized') and d.kind in 'iu':ar=ar.astype(float)/np.iinfo(d).max;ar=np.maximum(ar,-1) if d.kind=='i' else ar
  self.cache[k]=ar;return ar
 def prm(self,i):return self.j['meshes'][self.nodes[i]['mesh']]['primitives']
 def names(self,i):return self.j['meshes'][self.nodes[i]['mesh']].get('extras',{}).get('targetNames',[str(k) for k in range(len(self.prm(i)[0].get('targets',[])))])
 def duration(self,name):
  c=self.clips[name];return max(float(self.arr(x['input']).max()) for x in c['samplers'])
 def interp(self,t,v,secs,path,inter):
  if inter=='CUBICSPLINE':
   v=v.reshape(len(t),3,-1);base=v[:,1];dim=base.shape[1]
  else:base=v.reshape(len(t),-1)
  if secs<=t[0]:y=base[0]
  elif secs>=t[-1]:y=base[-1]
  else:
   k=np.searchsorted(t,secs,side='right')-1;dt=t[k+1]-t[k];u=(secs-t[k])/dt;a,b=base[k],base[k+1]
   if inter=='STEP':y=a
   elif inter=='CUBICSPLINE':y=(2*u**3-3*u*u+1)*a+(u**3-2*u*u+u)*dt*v[k,2]+(-2*u**3+3*u*u)*b+(u**3-u*u)*dt*v[k+1,0]
   elif path=='rotation':
    a,b=norm(a),norm(b);d=float(a@b)
    if d<0:b=-b;d=-d
    d=np.clip(d,-1,1)
    if d>.9995:y=(1-u)*a+u*b
    else:
     h=np.arccos(d);y=(np.sin((1-u)*h)*a+np.sin(u*h)*b)/np.sin(h)
   else:y=(1-u)*a+u*b
  return norm(y) if path=='rotation' else y
 def matrices(self,clip=None,secs=0,manual=None):
  delta={};weights={}
  if clip:
   for c in self.clips[clip]['channels']:
    n=c['target'].get('node');p=c['target']['path'];s=self.clips[clip]['samplers'][c['sampler']];t=self.arr(s['input']).ravel();v=self.arr(s['output']).astype(float);z=self.interp(t,v,secs,p,s.get('interpolation','LINEAR'))
    if p=='weights':weights[n]=z
    else:delta.setdefault(n,{})[p]=z
  if manual:weights.update(manual)
  cache={}
  def world(i):
   if i in cache:return cache[i]
   n=self.nodes[i];d=delta.get(i,{})
   if 'matrix'in n:
    if d:raise ValueError('animated matrix unsupported per glTF spec')
    M=np.asarray(n['matrix'],float).reshape(4,4).T
   else:
    M=np.eye(4);M[:3,:3]=Rotation.from_quat(d.get('rotation',n.get('rotation',[0,0,0,1]))).as_matrix()@np.diag(d.get('scale',n.get('scale',[1,1,1])));M[:3,3]=d.get('translation',n.get('translation',[0,0,0]))
   cache[i]=world(self.parent[i])@M if i in self.parent else M;return cache[i]
  for i in range(len(self.nodes)):world(i)
  return cache,weights
 def posed(self,i,world,weights):
  node=self.nodes[i];mat=world[i];out=[];Ns=[]
  for pr in self.prm(i):
   a=pr['attributes'];P=self.arr(a['POSITION']).astype(float).copy();N=self.arr(a['NORMAL']).astype(float).copy() if 'NORMAL'in a else None
   wt=weights.get(i,node.get('weights',self.j['meshes'][node['mesh']].get('weights',[0]*len(pr.get('targets',[])))))
   for w,t in zip(wt,pr.get('targets',[])):
    if not w:continue
    if 'POSITION'in t:P+=float(w)*self.arr(t['POSITION'])
    if N is not None and 'NORMAL'in t:N+=float(w)*self.arr(t['NORMAL'])
   H=np.c_[P,np.ones(len(P))]
   if 'skin'in node:
    sk=self.j['skins'][node['skin']];js=sk['joints'];inv=self.arr(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1) if 'inverseBindMatrices'in sk else np.repeat(np.eye(4)[None],len(js),axis=0);MS=np.asarray([world[x]for x in js])@inv
    jid=self.arr(a['JOINTS_0']).astype(int);w=self.arr(a['WEIGHTS_0']).astype(float);w=w/np.maximum(w.sum(1,keepdims=True),1e-15)
    pp=np.einsum('vkij,vj,vk->vi',MS[jid],H,w)[:,:3]
    if N is not None:nn=norm(np.einsum('vkij,vj,vk->vi',MS[jid][:,:,:3,:3],N,w))
   else:
    pp=(H@mat.T)[:,:3];nn=norm(N@np.linalg.inv(mat[:3,:3])) if N is not None else None
   out.append(pp)
   if N is not None:Ns.append(nn)
  return np.concatenate(out),np.concatenate(Ns) if len(Ns)==len(out) else None
 def static(self,i):
  pp=self.prm(i);attrs=set.intersection(*(set(p['attributes'])for p in pp));a={k:np.concatenate([self.arr(p['attributes'][k])for p in pp])for k in attrs};names=self.names(i);off=0;F=[]
  for p in pp:
   x=self.arr(p['indices']).reshape(-1,3).astype(int) if 'indices'in p else np.arange(len(self.arr(p['attributes']['POSITION']))).reshape(-1,3);F.append(x+off);off+=len(self.arr(p['attributes']['POSITION']))
  return a,np.vstack(F),names
 def weight_matrix(self,i,attrs,names):
  if 'skin'not in self.nodes[i]:return None
  sk=self.j['skins'][self.nodes[i]['skin']];J=np.array([names.index(self.nodes[v].get('name',''))for v in sk['joints']]);j=attrs['JOINTS_0'].astype(int);w=attrs['WEIGHTS_0'].astype(float);r=np.zeros((len(j),len(names)),np.float32);n=np.arange(len(j))
  for k in range(j.shape[1]):np.add.at(r,(n,J[j[:,k]]),w[:,k])
  return r
def align(src,target,sa,ta,sw,tw,tol=.0001):
 tree=cKDTree(src);dist,ids=tree.query(target,k=2);first=ids[:,0].copy();ok=dist[:,0]<=tol;amb=np.flatnonzero(ok&(dist[:,1]<=tol));amb_loss=0;resolved=0
 # Use exact UV/color/custom attribute matches, then joint weight identity for
 # duplicated rest locations. Equivalent source duplicates do not change pose.
 for k in amb:
  can=np.asarray(tree.query_ball_point(target[k],tol),int);d=np.linalg.norm(src[can]-target[k],axis=1);can=can[d<=d.min()+2e-7]
  for name in ['TEXCOORD_0','TEXCOORD_1','COLOR_0','__SKINTONEUNCOVERED','__DRAWING']:
   if len(can)>1 and name in sa and name in ta and sa[name].shape[1]==ta[name].shape[1]:
    v=np.max(np.abs(sa[name][can].astype(float)-ta[name][k].astype(float)),axis=1);can=can[v<=v.min()+1e-6]
  if len(can)>1 and sw is not None and tw is not None:
   w=np.max(abs(sw[can]-tw[k]),axis=1);can=can[w<=w.min()+1e-6]
  if len(can)>1:
   # Remain ambiguous unless coincident equivalents in available authored attrs.
   # Explicitly report all ambiguities; never hide pose error by rematching later.
   amb_loss+=1
  else:resolved+=1
  first[k]=int(can.min())
 return first,ok,{'points':len(target),'mapped':int(ok.sum()),'max_nearest_mm':float(dist[:,0].max()*1000),'unresolved_coincident_rest_groups_vertices':amb_loss,'resolved_multi_candidate_vertices':resolved}
def metric(a,b,idx,ok):
 if not ok.any():return None
 e=np.linalg.norm(a[idx[ok]]-b[ok],axis=1)*1000;return {'n':int(len(e)),'max_mm':float(e.max()),'rms_mm':float(np.sqrt(np.mean(e*e)))}
def summary(g):
 j=g.j;return {'sha256':sha(g.path),'bytes':len(g.path.read_bytes()),'nodes':len(g.nodes),'mesh_nodes':len(g.meshes),'meshes':len(j['meshes']),'skins':len(j.get('skins',[])),'materials':len(j.get('materials',[])),'images':len(j.get('images',[])),'textures':len(j.get('textures',[])),'extensions':j.get('extensionsUsed',[]),'animations':len(g.clips),'triangles':sum(len(g.static(i)[1])for i in g.meshes.values()),'clips':{x:{'seconds':g.duration(x),'channels':len(c['channels']),'bindings':sorted([g.nodes[ch['target']['node']].get('name','')+':'+ch['target']['path'] for ch in c['channels']])}for x,c in g.clips.items()}}
def main():
 p=argparse.ArgumentParser();p.add_argument('--native',type=Path,required=True);p.add_argument('--exported',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();A=GLB(a.native);B=GLB(a.exported);r={'scope':'actual paired ordinary native glTF control and Blender export; mapped semantic rest points; true source clip times','native':summary(A),'exported':summary(B)}
 wa,ma=A.matrices();wb,mb=B.matrices();aliases={k:k for k in A.meshes if k in B.meshes}
 # Actual known importer renamed Face→Mesh_33; one name alias permitted as
 # diagnostic only, verify neutral mapping and shape keys, resource gate fails.
 if 'Face'not in aliases and 'Mesh_33'in B.meshes:aliases['Face']='Mesh_33'
 r['mesh_name_aliases']=aliases;r['unmatched_source_meshes']=sorted(set(A.meshes)-set(aliases));r['unmatched_exported_meshes']=sorted(set(B.meshes)-set(aliases.values()))
 rows={};mapping={};skin_names=sorted(set(A.nodes[x].get('name','') for s in A.j.get('skins',[])for x in s['joints'])|set(B.nodes[x].get('name','')for s in B.j.get('skins',[])for x in s['joints']))
 for an,bn in aliases.items():
  i,j=A.meshes[an],B.meshes[bn];pa,na=A.posed(i,wa,ma);pb,nb=B.posed(j,wb,mb);aa,fa,mna=A.static(i);bb,fb,mnb=B.static(j);sa=A.weight_matrix(i,aa,skin_names);sb=B.weight_matrix(j,bb,skin_names)
  ab,okab,infoab=align(pa,pb,aa,bb,sa,sb);ba,okba,infoba=align(pb,pa,bb,aa,sb,sa);mapping[an]=(ab,okab,ba,okba)
  rest=[metric(pa,pb,ab,okab),metric(pb,pa,ba,okba)];atts={}
  for k in sorted(set(aa)|set(bb)):
   if k in ('POSITION','NORMAL','JOINTS_0','WEIGHTS_0'):continue
   if k not in aa or k not in bb or aa[k].shape[1]!=bb[k].shape[1]:atts[k]={'A':k in aa,'B':k in bb,'common_type':False};continue
   d=abs(aa[k][ab[okab]].astype(float)-bb[k][okab].astype(float));atts[k]={'A':True,'B':True,'common_type':True,'max_abs':float(d.max()) if len(d) else None,'rows_over_1e_5':int(np.any(d>1e-5,axis=1).sum())}
  skin=None
  if sa is not None and sb is not None:
   d=abs(sa[ab[okab]]-sb[okab]);skin={'max_weight_error':float(d.max()) if len(d) else None,'vertices_changed_over_1e_5':int(np.any(d>1e-5,axis=1).sum()),'A_influence_sum_maxerror':float(np.max(abs(sa.sum(1)-1))),'B_influence_sum_maxerror':float(np.max(abs(sb.sum(1)-1)))}
  normal=None
  if na is not None and nb is not None and okab.any():ang=np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',na[ab[okab]],nb[okab]),-1,1)));normal={'mean_deg':float(ang.mean()),'p95_deg':float(np.percentile(ang,95))}
  morph={}
  for name in set(mna)&set(mnb):
   x=np.zeros(len(mna));x[mna.index(name)]=1;y=np.zeros(len(mnb));y[mnb.index(name)]=1;pa1,_=A.posed(i,wa,{i:x});pb1,_=B.posed(j,wb,{j:y});morph[name]=metric(pa1-pa,pb1-pb,ab,okab)
  rows[an]={'B_mesh':bn,'A_vertices':len(pa),'B_vertices':len(pb),'A_triangles':len(fa),'B_triangles':len(fb),'neutral_A_to_B_mapping':infoba,'neutral_B_to_A_mapping':infoab,'neutral_bidir':rest,'attributes':atts,'skin':skin,'A_morph_names':mna,'B_morph_names':mnb,'morph_world_delta_errors':morph,'normal':normal,'A_materials':[p.get('material')for p in A.prm(i)],'B_materials':[p.get('material')for p in B.prm(j)]}
  print('mesh',an,'->',bn,infoab['mapped'],len(pb),infoba['mapped'],len(pa),'rest',rest,flush=True)
 r['mesh_diagnostics']=rows;r['clip_diagnostics']={};scope=['Idle_Look','Walk_Loop','Jump_Land','Q9e5_BlinkJaw'];times=np.linspace(0,1,9)
 for k in scope:
  choices=[x for x in B.clips if x.startswith(k+'_')];name=k if k in B.clips else choices[0] if len(choices)==1 else None
  rr={'source_clip':k,'export_clip':name,'prefix_matches':choices,'duration_A_s':A.duration(k),'duration_B_s':B.duration(name) if name else None,'samples':[]}
  if name is None:r['clip_diagnostics'][k]=rr;continue
  for t in times:
   sec=float(t*A.duration(k));w1,m1=A.matrices(k,sec);w2,m2=B.matrices(name,sec);d={}
   for an,bn in aliases.items():
    pa,_=A.posed(A.meshes[an],w1,m1);pb,_=B.posed(B.meshes[bn],w2,m2);ab,okab,ba,okba=mapping[an];d[an]=[metric(pa,pb,ab,okab),metric(pb,pa,ba,okba)]
   usable=[x for p in d.values()for x in p if x];rr['samples'].append({'fraction':float(t),'source_seconds':sec,'parts':d,'max_tracked_mm':max((x['max_mm']for x in usable),default=None),'max_part_rms_mm':max((x['rms_mm']for x in usable),default=None)})
   print('clip',k,t,rr['samples'][-1]['max_tracked_mm'],flush=True)
  r['clip_diagnostics'][k]=rr
 r['gates']={'exact_mesh_names':set(A.meshes)==set(B.meshes),'same_triangles_each_semantic_part':all(x['A_triangles']==x['B_triangles']for x in rows.values()) and len(aliases)==len(A.meshes),'complete_neutral_mapping_each_semantic_part':all(x['neutral_A_to_B_mapping']['mapped']==x['A_vertices'] and x['neutral_B_to_A_mapping']['mapped']==x['B_vertices'] for x in rows.values()) and len(aliases)==len(A.meshes),'neutral_max_0p1mm':all(all(y is not None and y['max_mm']<=.1 for y in x['neutral_bidir']) for x in rows.values()) and len(aliases)==len(A.meshes),'same_clip_names':set(A.clips)==set(B.clips),'same_morph_bindings':all(set(x['A_morph_names'])==set(x['B_morph_names'])for x in rows.values()) and len(aliases)==len(A.meshes),'tracked_pose_max_rms':all(z['export_clip'] and len(z['samples'])==9 and abs(z['duration_A_s']-z['duration_B_s'])<=1/24 and all(x['max_tracked_mm'] is not None and x['max_tracked_mm']<=.5 and x['max_part_rms_mm']<=.1 for x in z['samples'])for z in r['clip_diagnostics'].values()),'all_correspondence_unambiguous':all(x['neutral_A_to_B_mapping']['unresolved_coincident_rest_groups_vertices']==0 and x['neutral_B_to_A_mapping']['unresolved_coincident_rest_groups_vertices']==0 for x in rows.values())}
 save(a.output,r)
if __name__=='__main__':main()
