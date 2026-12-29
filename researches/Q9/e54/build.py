"""Only original native Run_Loop four right-leg rotation channels, exact key retention."""
from pathlib import Path
import sys,json,hashlib,struct,time,copy
import numpy as np
from scipy.spatial.transform import Rotation as R
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
SOURCE=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(SOURCE)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
m=PosedGLB(SOURCE);raw=SOURCE.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+jlen]);original=copy.deepcopy(doc);oldbin=raw[28+jlen:];buf=bytearray(oldbin);assert len(oldbin)==len(m.file.bin)
cn='Run_Loop';clipidx=next(i for i,a in enumerate(doc['animations'])if a['name']==cn);a=doc['animations'][clipidx];targets=['thigh_r','calf_r','foot_r','ball_r'];factors=np.array([.125,.375,.625,.875])
def add(x,old,target=None):
 buf.extend(b'\0'*(-len(buf)%4));offset=len(buf);x=np.ascontiguousarray(x,dtype='<f4');buf.extend(x.tobytes());v={'buffer':0,'byteOffset':offset,'byteLength':x.nbytes};i=len(doc['bufferViews']);doc['bufferViews'].append(v);ac=copy.deepcopy(old);ac.update(bufferView=i,count=len(x));ac.pop('byteOffset',None)
 if 'min'in old:ac['min']=x.reshape(len(x),-1).min(0).tolist()
 if 'max'in old:ac['max']=x.reshape(len(x),-1).max(0).tolist()
 k=len(doc['accessors']);doc['accessors'].append(ac);return k
def hermite(q0,q1,vc,tnew,tend):
 # Source-key endpoint chart: q(s)=exp(r(s)) q0, r in parent-space rotation vector.
 # First new key is exact common angular tangent; subsequent keys sample cubic
 # Hermite from first new key to original adjacent key; endpoint derivative
 # equals original side's source angular secant.
 rr=(q1*q0.inv()).as_rotvec();vside=rr/tend;eps=float(tnew[0]);w0=vc*eps;dt=tend-eps;rs=[w0]
 for t in tnew[1:]:
  u=(float(t)-eps)/dt;u2=u*u;u3=u*u*u;rs.append((2*u3-3*u2+1)*w0+(u3-2*u2+u)*dt*vc+(-2*u3+3*u2)*rr+(u3-u2)*dt*vside)
 vals=(R.from_rotvec(np.asarray(rs))*q0).as_quat();q=q0.as_quat();vals=np.where((vals@q<0)[:,None],-vals,vals).astype('<f4');return vals
rows=[];tic=time.monotonic();changed=set();addedtimes=None
for c in a['channels']:
 target=c['target'];name=doc['nodes'][target['node']]['name']
 if name not in targets or target['path']!='rotation':continue
 k=c['sampler'];assert sum(ch['sampler']==k for ch in a['channels'])==1 and k not in changed;changed.add(k);s=a['samplers'][k];assert s.get('interpolation','LINEAR')=='LINEAR'
 inp,out=s['input'],s['output'];t=m.array(inp).ravel().astype('<f4');v=m.array(out).astype('<f4');assert len(t)==58 and v.shape==(58,4)and np.array_equal(v[0].view('u4'),v[-1].view('u4'))
 T=float(t[-1]);assert float(t[0])==0
 E=float(t[1]);L=T-float(t[-2]);assert E>.01 and L>.01
 ts0=(E*factors).astype('<f4');ts1=(T-L*factors).astype('<f4');reversed1=T-ts1.astype(float)
 assert np.all(np.diff(ts0)>0)and np.all(np.diff(ts1)<0)
 Q=R.from_quat(v);vout=(Q[1]*Q[0].inv()).as_rotvec()/E;vin=(Q[-1]*Q[-2].inv()).as_rotvec()/L;common=.5*(vout+vin)
 val0=hermite(Q[0],Q[1],common,ts0.astype(float),E);val1=hermite(Q[-1],Q[-2],-common,reversed1,L)
 t2=np.r_[t[:1],ts0,t[1:-1],ts1[::-1],t[-1:]].astype('<f4');v2=np.vstack((v[:1],val0,v[1:-1],val1[::-1],v[-1:])).astype('<f4')
 assert len(t2)==66 and np.all(np.diff(t2)>0);idx=np.searchsorted(t2,t);assert np.array_equal(t2[idx].view('u4'),t.view('u4'))and np.array_equal(v2[idx].view('u4'),v.view('u4'))
 s['input']=add(t2.reshape(-1,1),doc['accessors'][inp]);s['output']=add(v2,doc['accessors'][out])
 added=list(map(float,np.r_[ts0,ts1[::-1]]));assert addedtimes is None or addedtimes==added;addedtimes=added
 rows.append({'node':name,'sampler':k,'original_input_output':[inp,out],'new_input_output':[s['input'],s['output']],'source_keys':58,'candidate_keys':66,'original_keys_bit_exact':True,'source_seam_angular_velocity_jump_deg_s':float(np.linalg.norm(vout-vin)*180/np.pi),'candidate_common_source_tangent_speed_deg_s':float(np.linalg.norm(common)*180/np.pi)})
assert len(changed)==4
# Compare document restoring only selected sampler input+output to original, dropping appended descriptors.
doc['buffers'][0]['byteLength']=len(buf);same=copy.deepcopy(doc);same['buffers'][0]['byteLength']=original['buffers'][0]['byteLength'];same['accessors']=same['accessors'][:len(original['accessors'])];same['bufferViews']=same['bufferViews'][:len(original['bufferViews'])]
for k in changed:same['animations'][clipidx]['samplers'][k]=original['animations'][clipidx]['samplers'][k]
assert same==original
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buf+=b'\0'*(-len(buf)%4);total=12+8+len(j)+8+len(buf)
p=D/'private-B.glb';p.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
b=PosedGLB(p);assert bytes(b.file.bin[:len(oldbin)])==oldbin
for r in rows:
 oo,nn=r['original_input_output'],r['new_input_output'];t=m.array(oo[0]).ravel().astype('<f4');v=m.array(oo[1]).astype('<f4');t2=b.array(nn[0]).ravel().astype('<f4');v2=b.array(nn[1]).astype('<f4');idx=np.searchsorted(t2,t);assert np.array_equal(t2[idx].view('u4'),t.view('u4'))and np.array_equal(v2[idx].view('u4'),v.view('u4'))
rec={'source_SHA256':sha(SOURCE),'candidate_SHA256':sha(p),'unchanged_document_except_selected_sampler_new_accessors':True,'original_BIN_prefix_exact':True,'source_native_animations':len(original['animations']),'source_native_clip_channels':len(a['channels']),'changed_channel_count':len(changed),'original_samples_exact':True,'actual_added_native_times_s':addedtimes,'changed':rows,'source_bytes':SOURCE.stat().st_size,'candidate_bytes':p.stat().st_size,'build_s':time.monotonic()-tic}
(D/'build-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
