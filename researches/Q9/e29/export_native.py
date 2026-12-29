"""Append actual vertex-cache glTF morphs; original source native buffers/tracks untouched."""
import sys,json,struct,hashlib,time,copy
import numpy as np
from constants import *
sys.path.insert(0,str(CANON/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
class AppendGLB:
 def __init__(self,g):
  self.doc=copy.deepcopy(g.doc);self.bin=bytearray(g.file.bin);self.prefix=len(self.bin)
 def add(self,data,kind='VEC3',bounds=False):
  x=np.ascontiguousarray(data,dtype='<f4')
  while len(self.bin)%4:self.bin.append(0)
  j=len(self.doc['bufferViews']);self.doc['bufferViews'].append({'buffer':0,'byteOffset':len(self.bin),'byteLength':x.nbytes});self.bin.extend(x.tobytes());a={'bufferView':j,'componentType':5126,'count':len(x),'type':kind}
  if bounds:a.update(min=x.reshape(len(x),-1).min(0).tolist(),max=x.reshape(len(x),-1).max(0).tolist())
  i=len(self.doc['accessors']);self.doc['accessors'].append(a);return i
 def write(self,path):
  j=self.doc;j['buffers'][0]['byteLength']=len(self.bin);b=json.dumps(j,separators=(',',':'),ensure_ascii=True).encode();b+=b' '*((-len(b))%4);self.bin.extend(b'\0'*((-len(self.bin))%4));path.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(b)+8+len(self.bin))+struct.pack('<II',len(b),0x4e4f534a)+b+struct.pack('<II',len(self.bin),0x004e4942)+self.bin)
def skin_matrix(g,node,at,place):
 s=g.doc['skins'][node['skin']];m=np.array([place[j]for j in s['joints']])@g.array(s['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1);sids=range(sum(k.startswith('JOINTS_')for k in at));j=np.hstack([g.array(at[f'JOINTS_{k}'])for k in sids]).astype(int);w=np.hstack([g.array(at[f'WEIGHTS_{k}'])for k in sids]);return np.einsum('vj,vjab->vab',w/w.sum(1,keepdims=True),m[j])
def normal(P,F):
 c=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);n=np.zeros_like(P)
 for k in range(3):np.add.at(n,F[:,k],c)
 L=np.linalg.norm(n,axis=1);return n/np.maximum(L[:,None],1e-30),L
def main():
 start=time.monotonic();assert sha(SOURCE)==SOURCE_SHA;g=PosedGLB(SOURCE);a=AppendGLB(g);q=a.doc;raw=np.load(ROOT/'private-sim-raw.npz');i0=np.load(ROOT/'private-initial.npz');anim=next(x for x in q['animations']if x['name']==CLIP);count=len(FRAMES);times=np.r_[0.,np.array(FRAMES)/30];Wout=np.zeros((count+1,count),'f4');Wout[1:]=np.eye(count);ta=a.add(times,'SCALAR',True);wa=a.add(Wout.ravel(),'SCALAR')
 roster={n:(i,k,p)for i,k,n,p in g.surfaces()if n in OWNED};assert len(roster)==len(OWNED);poses=[g.world(moved=g._at_time(CLIP,t/30))for t in FRAMES]
 receipt={};names=[f'D17_frame_{t:03d}'for t in FRAMES]
 for n in OWNED:
  i,k,p=roster[n];node=g.nodes[i];midx=node['mesh'];mesh=q['meshes'][midx];pr=mesh['primitives'][k];at=p['attributes'];P=g.array(at['POSITION']);Nn=g.array(at['NORMAL']);F=g.triangles(n,p);move=i0['lower_raw']if n==PANEL else i0[n+'_affected'];assert not p.get('targets')and len(mesh['primitives'])==1
  if not move.any():receipt[n]={'moved_rows':0,'untouched_original':True};continue
  target=[];z=raw[n];condmax=0.;maxerr=0.;badnormal=0
  for t,pl in enumerate(poses):
   if time.monotonic()-start>600:raise SystemExit('STOP export wall cap')
   M=skin_matrix(g,node,at,pl);h=M[move,:3,:3];c=np.linalg.cond(h);condmax=max(condmax,float(c.max()))
   if c.max()>1e5 or not np.isfinite(c).all():raise SystemExit('STOP inverse native skin conditioning')
   d=np.zeros_like(P);dn=np.zeros_like(Nn)
   if t:
    d[move]=np.linalg.solve(h,(z[t,move]-M[move,:3,3])[:,:,None])[:,:,0]-P[move]
    norm,L=normal(z[t],F);good=move&(L>1e-20);badnormal+=int((move&~good).sum());u=np.linalg.solve(M[good,:3,:3],norm[good,:,None])[:,:,0];ln=np.linalg.norm(u,axis=1);dn[good]=u/np.maximum(ln[:,None],1e-30)-Nn[good]
   read=np.einsum('vab,vb->va',M[:,:3,:3],P+d.astype('f4').astype(float))+M[:,:3,3];err=float(np.linalg.norm(read-z[t],axis=1).max());maxerr=max(maxerr,err)
   target.append({'POSITION':a.add(d,bounds=True),'NORMAL':a.add(dn)})
  pr['targets']=target;mesh['weights']=[0.]*count;mesh.setdefault('extras',{})['targetNames']=names
  si=len(anim['samplers']);anim['samplers'].append({'input':ta,'output':wa,'interpolation':'LINEAR'});anim['channels'].append({'sampler':si,'target':{'node':i,'path':'weights'}})
  receipt[n]={'moved_rows':int(move.sum()),'inverse_skin_max_condition':condmax,'encoded_key_max_mm':maxerr*1000,'zero_area_normal_rows_kept':badnormal}
 path=ROOT/'private-candidate.glb';a.write(path);gg=PosedGLB(path);z=gg.doc;orig=g.doc
 assert bytes(gg.file.bin[:len(g.file.bin)])==bytes(g.file.bin)
 for key,val in orig.items():
  if key not in ('meshes','animations','buffers','accessors','bufferViews'):assert z[key]==val,key
 for key in ('accessors','bufferViews'):assert z[key][:len(orig[key])]==orig[key]
 for x,y in zip(orig['meshes'],z['meshes']):
  if x==y:continue
  yy=copy.deepcopy(y);yy.pop('weights');yy['extras'].pop('targetNames')
  if not yy['extras']:yy.pop('extras')
  yy['primitives'][0].pop('targets');assert yy==x
 for x,y in zip(orig['animations'],z['animations']):
  if x!=y:assert x['name']==CLIP and y['channels'][:len(x['channels'])]==x['channels']and y['samplers'][:len(x['samplers'])]==x['samplers']
 result={'source_sha256':SOURCE_SHA,'candidate_sha256':sha(path),'bin_prefix_exact':True,'original_accessors_views_exact':True,'original_nodes_skins_materials_attributes_animations_exact':True,'actual_morph_key_count':count,'native_owned_primitives':receipt,'native_added_weight_channels':len(anim['channels'])-len(g.clip(CLIP)['channels']),'seconds':time.monotonic()-start,'normal_morph_scope':'Actual current area-weighted world surface normals converted back to known source skin linear operator; pristine initial/source-upper original N, no fit.'}
 (ROOT/'export-receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
