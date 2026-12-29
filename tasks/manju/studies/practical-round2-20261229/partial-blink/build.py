"""Actual old Manju local partial blink via native ocular chart and harmonic skin control."""
import sys,json,hashlib,struct,copy
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
P=Path(__import__('os').path.expandvars('${ANIMAKE_MANJU_OPTICAL_TANGENT_WORK}/candidate.glb'));sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P)=='c0ffcfa29b0891ee834d14aabf51688571838f2fb7f8119ef941df7a928a907d'
mp=json.loads((D/'private-native-rings.json').read_text());cp=json.loads((D/'private-chart.json').read_text());prep=json.loads((D/'preflight.json').read_text());assert prep['source_sha256']==sha(P)
A=PosedGLB(P);s={n:(i,k,p)for i,k,n,p in A.surfaces()}
raw=P.read_bytes();magic,v,total=struct.unpack_from('<4sII',raw);assert (magic,v,total)==(b'glTF',2,len(raw));jl,kind=struct.unpack_from('<II',raw,12);assert kind==0x4e4f534a
j=json.loads(raw[20:20+jl]);orig=copy.deepcopy(j);off=20+jl;bl,bk=struct.unpack_from('<II',raw,off);assert bk==0x004e4942 and off+8+bl==len(raw);bin0=raw[off+8:];buf=bytearray(bin0)
def append(a,kind,target=None,minmax=False):
 a=np.asarray(a,dtype='<f4');assert np.isfinite(a).all()
 while len(buf)%4:buf.append(0)
 offset=len(buf);payload=a.tobytes();buf.extend(payload);vi=len(j['bufferViews'])
 view={'buffer':0,'byteOffset':offset,'byteLength':len(payload)}
 if target is not None:view['target']=target
 j['bufferViews'].append(view);ai=len(j['accessors']);ac={'bufferView':vi,'byteOffset':0,'componentType':5126,'count':len(a),'type':kind}
 if minmax:ac.update(min=np.atleast_1d(a.min(0)).tolist(),max=np.atleast_1d(a.max(0)).tolist())
 j['accessors'].append(ac);return ai
def normal_rows(P,F,dp,authored):
 # Actual welded old physical index. The relative geometric change is applied to original authored normals.
 Q,inv=np.unique(P,axis=0,return_inverse=True);G=inv[F];delta=np.zeros_like(Q)
 for i in range(len(inv)):delta[inv[i]]=dp[i]
 assert np.array_equal(delta[inv],dp)
 def N(x):
  t=x[G];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);o=np.zeros_like(x)
  for k in range(3):np.add.at(o,G[:,k],n)
  return o/np.maximum(np.linalg.norm(o,axis=1)[:,None],1e-30)
 n0=N(Q);n1=N(Q+delta);new=authored+(n1-n0)[inv]
 new/=np.maximum(np.linalg.norm(new,axis=1)[:,None],1e-30)
 faces=np.any(np.any(dp!=0,axis=1)[F],axis=1)
 touched=np.unique(inv[F[faces]].ravel());mask=np.isin(inv,touched)
 dn=np.zeros_like(authored,dtype='<f4');dn[mask]=(new[mask]-authored[mask]).astype('<f4');return dn
hn,hk,hp=s['head/0'];ha=hp['attributes'];h=A.array(ha['POSITION']);HF=A.triangles('head/0',hp);H,hinv=np.unique(h,axis=0,return_inverse=True);G=hinv[HF];E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0)
L=np.linalg.norm(H[E[:,1]]-H[E[:,0]],axis=1);assert L.min()>0
ii=np.r_[E[:,0],E[:,1]];jj=np.r_[E[:,1],E[:,0]]
S=coo_matrix((np.r_[L,L],(ii,jj)),shape=(len(H),len(H))).tocsr();W=coo_matrix((1/np.r_[L,L],(ii,jj)),shape=S.shape).tocsr();lap=diags(np.asarray(W.sum(1)).ravel())-W
hd=np.zeros_like(H);supports=np.zeros(len(H),bool);eye_data={};targets={}
for side in ('R','L'):
 m=mp[side];chart=cp[side];name=f'eye.{side}/0';en,ek,p=s[name];at=p['attributes'];q=A.array(at['POSITION']);oldN=A.array(at['NORMAL']);F=A.triangles(name,p)
 rr=np.array(m['eye_raw_rows']['6']);hs=np.array(m['skin_raw_ids']);C=np.asarray(chart['center']);axes=np.asarray(chart['axes']);X=(q-C)@axes.T*1000.;rim=X[rr];l,r=chart['canthi_ring_indices']
 x,y,z=X.T;chord=np.interp(x,rim[[l,r],0],rim[[l,r],1]);hrel=y-chord;moving=hrel>1e-9;assert not moving[m['eye_center_raw_id']]
 assert np.all(~moving[rr[np.asarray(chart['lower_ring_indices'])]])
 assert np.array_equal(q[rr],h[hs])
 # Sample the same actual optical triangle surface at reparameterized 2D location.
 tri=X[F];a=tri[:,0,:2];e=tri[:,1,:2]-a;f=tri[:,2,:2]-a;den=e[:,0]*f[:,1]-e[:,1]*f[:,0];assert np.min(np.abs(den))>1e-7
 ed=np.zeros_like(q,dtype='<f4');bary_max_resid=0.;minw=1.
 for k in np.flatnonzero(moving):
  yy=chord[k]+.25*hrel[k];xy=np.array([x[k],yy]);d=xy-a
  u=(d[:,0]*f[:,1]-d[:,1]*f[:,0])/den;v=(e[:,0]*d[:,1]-e[:,1]*d[:,0])/den;w=np.column_stack((1-u-v,u,v))
  ti=int(np.argmax(w.min(1)));assert w[ti].min()>=-1e-8,(side,k,w[ti])
  targetZ=float(w[ti]@tri[ti,:,2]);bary_max_resid=max(bary_max_resid,float(np.linalg.norm(w[ti]@tri[ti,:,:2]-xy)));minw=min(minw,float(w[ti].min()))
  ed[k]=(((yy-y[k])*axes[1]+(targetZ-z[k])*axes[2])/1000.).astype('<f4')
 # Native raw P shared exactly and identical raw float32 Delta assigned to every physical skin duplicate.
 clear=dijkstra(S,directed=False,indices=hinv[hs],min_only=True)*1000;region=clear<18.
 assert not np.any(region&supports);supports|=region;bd=hinv[hs];assert len(np.unique(bd))==36
 free=np.flatnonzero(region&~np.isin(np.arange(len(H)),bd));hd[bd]=ed[rr]
 sol=spsolve(lap[free][:,free].tocsc(),-(lap[free][:,bd]@hd[bd]))
 assert sol.shape==(len(free),3) and np.isfinite(sol).all();hd[free]=sol
 assert np.array_equal(hd[bd].astype('<f4'),ed[rr])
 dn=normal_rows(q,F,ed,oldN);targets[name]=(ed,dn);eye_data[side]={'actual_optic_V':len(q),'moved_upper_raw_rows':int(np.any(ed!=0,axis=1).sum()),'protected_lower_raw_rows':int((~moving).sum()),'center_exact':bool(np.all(ed[m['eye_center_raw_id']]==0)),'lower_arc_exact':bool(np.all(ed[rr[np.array(chart['lower_ring_indices'])]]==0)),'actual_max_eye_motion_mm':float(np.linalg.norm(ed,axis=1).max()*1000),'actual_max_skin_local_motion_mm':float(np.linalg.norm(hd[region],axis=1).max()*1000),'welded_local_support_V':int(region.sum()),'harmonic_free_V':len(free),'harmonic_residual_inf':float(np.abs(lap[free]@hd).max()),'optical_chart_bary_residual_mm':bary_max_resid,'min_chart_bary':minw}
hd=hd[hinv].astype('<f4');assert np.all(hd[~supports[hinv]]==0)
targets['head/0']=(hd,normal_rows(h,HF,hd,A.array(ha['NORMAL'])))
nodes=[]
for name,(dp,dn) in targets.items():
 n,k,p=s[name];mi=j['nodes'][n]['mesh'];msh=j['meshes'][mi];prim=msh['primitives'][k];assert 'targets'not in prim and len(msh['primitives'])==1
 assert not A.morph_names(n); assert len(dp)==len(dn)==A.doc['accessors'][p['attributes']['POSITION']]['count']
 prim['targets']=[{'POSITION':append(dp,'VEC3',34962,True),'NORMAL':append(dn,'VEC3',34962)}];msh['weights']=[0.];msh.setdefault('extras',{})['targetNames']=['Blink'];nodes.append(n)
t=append(np.array([0,.2,.4,.6,.8]),'SCALAR',minmax=True);w=append(np.array([0,.5,1,.5,0]),'SCALAR',minmax=True)
j['animations'].append({'name':'Blink and return','samplers':[{'input':t,'output':w,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':n,'path':'weights'}}for n in nodes]})
j['buffers'][0]['byteLength']=len(buf);js=json.dumps(j,separators=(',',':'),ensure_ascii=False).encode();js+=b' '*((-len(js))%4);buf.extend(b'\0'*((-len(buf))%4))
dest=D/'candidate.glb';dest.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+bytes(buf))
out={'source_sha256':sha(P),'candidate_sha256':sha(dest),'old_BIN_prefix_exact':bytes(buf[:len(bin0)])==bin0,'old_native_pose_bindings_intact':True,'native_Blink_mesh_nodes':nodes,'head_raw_moved_rows':int(np.any(hd!=0,axis=1).sum()),'head_raw_local_support_rows':int(supports[hinv].sum()),'outside_local_head_raw_delta0':True,'eye_data':eye_data,'target_rows':{name:{'changed_P':int(np.any(dp!=0,axis=1).sum()),'changed_N':int(np.any(dn!=0,axis=1).sum())}for name,(dp,dn)in targets.items()}}
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
