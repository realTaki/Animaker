"""Partition exact native original GLB into eight-ring observations and eval-only truth."""
from pathlib import Path
import argparse,hashlib,json,struct,numpy as np
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'config.json').read_text())
def decode(path,select):
 raw=Path(path).read_bytes();ln,typ=struct.unpack_from('<II',raw,12);assert typ==0x4e4f534a
 j=json.loads(raw[20:20+ln]);n,typ=struct.unpack_from('<II',raw,20+ln);assert typ==0x004e4942;b0=28+ln
 def get(i):
  a=j['accessors'][i];b=j['bufferViews'][a['bufferView']];ct={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']];dt=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4',5121:'u1'}[a['componentType']]);o=b0+b.get('byteOffset',0)+a.get('byteOffset',0)
  assert 'sparse' not in a
  st=b.get('byteStride',ct*dt.itemsize)
  z=np.ndarray((a['count'],ct),dtype=dt,buffer=raw,offset=o,strides=(st,dt.itemsize)).copy();return z
 parent={c:i for i,node in enumerate(j['nodes'])for c in node.get('children',[])}
 out=[]
 for i,node in enumerate(j['nodes']):
  if 'mesh' not in node:continue
  m=j['meshes'][node['mesh']];name=node.get('extras',{}).get('originalName',node.get('name',m.get('name','')))
  if not select(node,name):continue
  k=i
  while True:
   n=j['nodes'][k];assert not any(a in n for a in ('translation','rotation','scale','matrix')),f'nonidentity source transform: {name}/{n.get("name")}'
   if k not in parent:break
   k=parent[k]
  assert len(m['primitives'])==1
  p=m['primitives'][0];assert p.get('mode',4)==4 and 'indices'in p
  A=p['attributes'];V=get(A['POSITION']).astype(np.float64);F=get(p['indices']).astype(np.int64).reshape(-1,3);UV=get(A['TEXCOORD_0']) if 'TEXCOORD_0'in A else None
  out.append({'name':name,'P':V,'F':F,'UV':UV,'node_idx':i})
 return out
def section_layout(role,P,F,UV,N):
 assert len(P)==N*12+2 and len(F)==N*24 and UV is not None
 if role=='Willow':R=np.arange(1,len(P)-1).reshape(N,12);root=0;tip=len(P)-1
 else:R=np.arange(N*12).reshape(N,12);root=N*12;tip=N*12+1
 # Exact indexed section contract: poles only touch first/last ring; every
 # other triangle spans adjacent native rings and all mesh indices covered.
 rm=np.full(len(P),-1,int);rm[R.ravel()]=np.repeat(np.arange(N),12)
 rp=F[(F==root).any(1)];tp=F[(F==tip).any(1)];assert len(rp)==12 and len(tp)==12
 assert set(np.unique(rp))==set(R[0])|{root} and set(np.unique(tp))==set(R[-1])|{tip}
 other=F[(F!=root).all(1)&(F!=tip).all(1)];rr=rm[other]
 assert (rr.min(1)>=0).all() and (rr.max(1)-rr.min(1)==1).all()
 assert all((rr.min(1)==i).sum()==24 for i in range(N-1))
 assert np.unique(F).size==len(P)
 # Actual V/t grid per ring; glTF UV orientation may use 1-v so monotonic
 # either sign, but each station must be a constant native longitudinal t.
 uv=UV[R];assert np.max(np.ptp(uv[:,:,1],axis=1))<1e-6
 assert np.all(np.diff(uv[:,0,1])>0) or np.all(np.diff(uv[:,0,1])<0)
 return R,root,tip
def main():
 ap=argparse.ArgumentParser()
 for s in ['willow-hair','willow-guide','willow-head','willow-head-array','willow-video','manju-hair','manju-guide','manju-sweep','manju-video']:
  ap.add_argument('--'+s,type=Path,required=True)
 ap.add_argument('--out',type=Path,default=ROOT/'run')
 a=ap.parse_args();run=a.out;assert not (run/'observation').exists() and not(run/'eval-only').exists();run.mkdir(parents=True,exist_ok=True)
 obsdir=run/'observation';truthdir=run/'eval-only';obsdir.mkdir();truthdir.mkdir()
 files={'Willow':{'hair':a.willow_hair,'guide':a.willow_guide,'head':a.willow_head,'head_array':a.willow_head_array,'video':a.willow_video},'Manju':{'hair':a.manju_hair,'guide':a.manju_guide,'sweep':a.manju_sweep,'video':a.manju_video}}
 rec={'config_sha':sha(ROOT/'config.json'),'roles':{},'note':'Native GLB raw P/I read once to partition true observed section controls and withheld evaluation. Only the observation folder is accepted by fitter.'}
 all_obs=[]
 for role,fp in files.items():
  meta=cfg['sources'][role]
  h={k:sha(v)for k,v in fp.items()}
  for k,v in h.items():assert v==meta[k+'_sha256'],(role,k,v)
  if role=='Willow':
   hair=decode(fp['hair'],lambda n,name: 'family' in n.get('extras',{}));assert len(hair)==29
   rr=json.loads(fp['head_array'].read_text());head=[{'name':q['name'],'P':np.asarray(q['P'],np.float32).astype(float),'F':np.asarray(q['F'],int)}for q in rr];head_skin=head[0]
   assert len(head)==15
  else:
   hair=decode(fp['hair'],lambda n,name:n.get('extras',{}).get('region')=='hair' and not (n.get('extras',{}).get('decoration') or n.get('extras',{}).get('outline')));assert len(hair)==73
   head=decode(fp['hair'],lambda n,name:name=='semantic_063_head');assert len(head)==1;head_skin=head[0]
  H=float(np.ptp(head_skin['P'][:,1]));assert H>0
  full={};ct=[]
  for k,m in enumerate(hair+head):
   key='prim'+str(k);full[key+'_P']=m['P'];full[key+'_F']=m['F'];ct.append({'key':key,'name':m['name'],'kind':'hair'if k<len(hair)else'head','V':len(m['P']),'T':len(m['F'])})
  np.savez_compressed(truthdir/f'{role}-context.npz',**full)
  rtruth={'context':ct,'H':H,'source_sha':h,'locks':[]}
  for li in meta['locks']:
   id=li['id'];N=li['rings'];m=next(m for m in hair if m['name']==li['name'])
   P,F,UV=m['P'],m['F'],m['UV'];R,rt,tp=section_layout(role,P,F,UV,N)
   # Choose eight ordinal indices without looking at geometry distances.
   oi=np.rint(np.linspace(0,N-1,8)).astype(int);assert len(np.unique(oi))==8
   ctrl=P[R[oi][:,[0,6,3,9]]];root=P[rt];tip=P[tp]
   support=np.vstack([ctrl.reshape(-1,3),root,tip]);c=(support.min(0)+support.max(0))/2;span=float(np.ptp(support,axis=0).max()*cfg['camera']['span_factor'])
   d=tip-root;d[1]=0
   if np.linalg.norm(d)<.005*H:d=np.array([0.,0.,1.])
   d=d/np.linalg.norm(d)*cfg['edit']['tip_H']*H
   t=np.zeros(len(P));t[R.ravel()]=np.repeat((np.arange(N)+1)/(N+1),12);t[rt]=0;t[tp]=1
   hidden=np.setdiff1d(np.arange(N),oi)
   op={'id':id,'role':role,'native_name':m['name'],'N':N,'native_triangle_cap':len(F),'H':H,'observed_ring_indices':oi.tolist(),'observed_t':((oi+1)/(N+1)).tolist(),'points_L_R_F_B':ctrl.tolist(),'root':root.tolist(),'tip':tip.tolist(),'camera_center':c.tolist(),'camera_span':span,'edit_vector':d.tolist()}
   all_obs.append(op)
   path=truthdir/f'{id}-native.npz';np.savez_compressed(path,P=P,F=F,UV=UV,R=R,root=np.array(rt),tip=np.array(tp),t=t,hidden=hidden)
   rtruth['locks'].append({'id':id,'name':m['name'],'native_sha':sha(path),'native_node_index':m['node_idx'],'nativeV':len(P),'nativeT':len(F),'observed_indices':oi.tolist(),'withheld_ring_count':len(hidden),'uv_section_contract':True})
  (truthdir/f'{role}-receipt.json').write_text(json.dumps(rtruth,indent=2)+'\n')
  rec['roles'][role]={'source_sha':h,'head_normalization_H':H,'locks':rtruth['locks'],'context_sha':sha(truthdir/f'{role}-context.npz'),'truth_receipt_sha':sha(truthdir/f'{role}-receipt.json')}
 # Fitter receives only this packet, not source path, actual raw other ring
 # positions, native triangle connectivity, source context or truth files.
 (obsdir/'packet.json').write_text(json.dumps({'schema':'q3.e9.observed-8','config_sha':rec['config_sha'],'locks':all_obs},indent=2)+'\n')
 rec['observation_sha']=sha(obsdir/'packet.json');(run/'prepared.json').write_text(json.dumps(rec,indent=2)+'\n')
 print('Prepared observation',rec['observation_sha'],'truth receipts separate',[(x['id'],x['N'])for x in all_obs])
if __name__=='__main__':main()
