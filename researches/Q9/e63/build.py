"""Actual existing native source poses, one fixed A/B crossfade per start. No ideal target."""
from pathlib import Path
import json,sys,hashlib,struct,copy,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,slerp
from transition_spec import DURATION,KEYS,WALK,RUN,starts,run_phase,source_times,smooth,clipname
S=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
m=PosedGLB(S);raw=S.read_bytes();jl=struct.unpack_from('<I',raw,12)[0];orig=json.loads(raw[20:20+jl]);bin0=raw[28+jl:];assert bytes(m.file.bin)==bin0
W=m.clip('Walk_Loop');R=m.clip('Run_Loop');keys=[(c['target']['node'],c['target']['path'])for c in W['channels']];assert keys==[(c['target']['node'],c['target']['path'])for c in R['channels']]and len(keys)==53
assert all(c['target']['path']in ('rotation','translation')for c in W['channels'])
def raw_append(doc,buf,x,old):
 assert 'sparse'not in old
 x=np.ascontiguousarray(x,dtype='<f4');buf.extend(b'\0'*(-len(buf)%4));off=len(buf);buf.extend(x.tobytes());view={'buffer':0,'byteOffset':off,'byteLength':x.nbytes};k=len(doc['bufferViews']);doc['bufferViews'].append(view);a=copy.deepcopy(old);a.update(bufferView=k,count=len(x));a.pop('byteOffset',None)
 if 'min'in a:a['min']=x.reshape(len(x),-1).min(0).tolist()
 if 'max'in a:a['max']=x.reshape(len(x),-1).max(0).tolist()
 j=len(doc['accessors']);doc['accessors'].append(a);return j
def make(arm):
 tic=time.monotonic();doc=copy.deepcopy(orig);buf=bytearray(bin0);rows=[];allv=[]
 tm=raw_append(doc,buf,KEYS.reshape(-1,1),orig['accessors'][W['samplers'][0]['input']]);assert len(KEYS)==25
 for i,p in enumerate(starts):
  vals={k:[]for k in keys};sourcetime=[]
  for t in KEYS:
   tw,tr=source_times(arm,i,float(t));w=smooth(float(t));a=m._at_time('Walk_Loop',tw);b=m._at_time('Run_Loop',tr);assert set(a)==set(b)==set(keys);sourcetime.append([tw,tr,w])
   for k in keys:
    val=slerp(a[k],b[k],w) if k[1]=='rotation'else (1-w)*a[k]+w*b[k]
    if k[1]=='rotation':
     val=val/np.linalg.norm(val)
     if vals[k]and np.dot(vals[k][-1],val)<0:val=-val
    vals[k].append(val)
  anim=copy.deepcopy(W);anim['name']=clipname(i);acc={}
  for c in anim['channels']:
   k=(c['target']['node'],c['target']['path']);s=anim['samplers'][c['sampler']];a=np.asarray(vals[k],dtype='<f4');s['input']=tm;s['output']=raw_append(doc,buf,a,orig['accessors'][s['output']]);s['interpolation']='LINEAR';acc[k]=s['output']
  doc['animations'].append(anim);rows.append({'clip':anim['name'],'actual_walk_start_phase':float(p),'actual_run_start_phase':run_phase(arm,p),'actual_source_times_and_weights_at_keys':sourcetime,'native_channel_count':len(keys),'native_keys_per_channel':len(KEYS),'exact_float32_duration_s':DURATION});allv.append((acc,vals))
 doc['buffers'][0]['byteLength']=len(buf);same=copy.deepcopy(doc);same['animations']=same['animations'][:len(orig['animations'])];same['buffers'][0]['byteLength']=orig['buffers'][0]['byteLength'];same['bufferViews']=same['bufferViews'][:len(orig['bufferViews'])];same['accessors']=same['accessors'][:len(orig['accessors'])];assert same==orig
 j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buf+=b'\0'*(-len(buf)%4);p=D/f'private-{arm}.glb';total=12+8+len(j)+8+len(buf);p.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 o=PosedGLB(p);assert bytes(o.file.bin[:len(bin0)])==bin0 and o.doc['animations'][:len(orig['animations'])]==orig['animations']
 assert np.array_equal(o.array(tm).ravel().astype('<f4').view('u4'),KEYS.view('u4'))
 for acc,val in allv:
  for k,v in val.items():assert np.array_equal(o.array(acc[k]).astype('<f4').view('u4'),np.asarray(v,dtype='<f4').view('u4'))
 return {'candidate_SHA256':sha(p),'original_BIN_prefix_exact':True,'original_full_document_unchanged_except_append_views_accessors_4_clips':True,'original_actual_clip_count':len(orig['animations']),'actual_new_clips':rows,'all_new_actual_decoded_float32_arrays_exact':True,'bytes':p.stat().st_size,'seconds':time.monotonic()-tic}
r={'scope':'Original actual author native Walk/Run used as actual rate-known source pose streams; same smoothstep .20s, 25 native keys, same original raw source model, A same initial normalized phase, B fixed source-only EXIT/swing chart initial destination phase. No phase warping during crossfade, no ideal target.','source_SHA256':sha(S),'corrected_source_phase_map_SHA256':sha(D/'source-phase-map-corrected.json'),'actual_native_new_clip_times_s':KEYS.tolist(),'arms':{a:make(a)for a in 'AB'}}
(D/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
