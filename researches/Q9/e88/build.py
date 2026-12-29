"""One standard portable appended clip, actual authored source disjoint tracks."""
from compose_native import *
from layer_plan import *
from pathlib import Path
import json,struct,copy,time,hashlib
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
t0=time.monotonic();assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
g=PosedGLB(S);lo,up=source_mask(g);P,U=g.clip_length(LOW),g.clip_length(UP);lower=g.clip(LOW);upper=g.clip(UP);assert len(lo)==10 and len(up)==43
keys=g.array(lower['samplers'][next(iter(lo.values()))['sampler']]['input']).ravel();src,times=plan(keys,P,U);assert len(times)==133
raw=S.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];old=json.loads(raw[20:20+jlen]);oldbin=raw[28+jlen:];assert oldbin==g.file.bin
doc=copy.deepcopy(old);buf=bytearray(oldbin);clip=copy.deepcopy(upper);clip['name']=NEW
def append(x,typ,extrema=False):
    x=np.ascontiguousarray(x,'<f4');buf.extend(b'\0'*(-len(buf)%4));off=len(buf);buf.extend(x.tobytes())
    v=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':x.nbytes})
    a={'bufferView':v,'componentType':5126,'count':len(x),'type':typ}
    if extrema:a.update(min=x.reshape(len(x),-1).min(0).tolist(),max=x.reshape(len(x),-1).max(0).tolist())
    idx=len(doc['accessors']);doc['accessors'].append(a);return idx
i_time=append(times,'SCALAR',True);rows=[];expect={}
end=g._at_time(LOW,phase(g,U))
for k,ch in lo.items():
    s=lower['samplers'][ch['sampler']];v=g.array(s['output']).astype('<f4');ss=np.asarray([v[j]for _,j,_ in src],dtype='<f4')
    assert np.array_equal(v[0].view('u4'),v[-1].view('u4'));vv=np.asarray(end[k],float)
    if k[1]=='rotation':vv=vv/np.linalg.norm(vv)
    Q=np.concatenate([ss,vv[None].astype('<f4')]);assert len(Q)==len(times)
    out=append(Q,'VEC4'if k[1]=='rotation'else'VEC3')
    ksam=len(clip['samplers']);clip['samplers'].append({'input':i_time,'output':out,'interpolation':'LINEAR'})
    chn=copy.deepcopy(ch);chn['sampler']=ksam;clip['channels'].append(chn);expect[out]=Q
    rows.append({'node':k[0],'native_name':g.nodes[k[0]]['name'],'path':k[1],'original_source_sampler_output':s['output'],'new_output':out,'true_repeated_source_value_count':len(ss),'partial_endpoint_interpolated':True,'source_exact_repeat_values_bitwise':bool(np.array_equal(ss.view('u4'),v[[j for _,j,_ in src]].view('u4')))})
assert len(clip['channels'])==53 and clip['channels'][:len(upper['channels'])]==upper['channels'] and clip['samplers'][:len(upper['samplers'])]==upper['samplers']
doc['animations'].append(clip);doc['buffers'][0]['byteLength']=len(buf);same=copy.deepcopy(doc);same['animations'].pop();same['buffers'][0]['byteLength']=old['buffers'][0]['byteLength'];same['bufferViews']=same['bufferViews'][:len(old['bufferViews'])];same['accessors']=same['accessors'][:len(old['accessors'])];assert same==old
j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buf+=b'\0'*(-len(buf)%4);p=D/'private-portable.glb';size=12+8+len(j)+8+len(buf);p.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
o=PosedGLB(p);assert o.file.bin[:len(oldbin)]==oldbin and o.doc['animations'][:-1]==old['animations'] and np.array_equal(o.array(i_time).ravel().astype('<f4').view('u4'),times.view('u4'))
assert all(np.array_equal(o.array(k).astype('<f4').view('u4'),v.view('u4'))for k,v in expect.items())
assert o.clip_length(NEW)==U
r={'scope':'Portable one appended native source composite: original exact actual 43 authored upper source channels and original sampler refs, ten disjoint lower source copied each original keyed value across full cycles and one exact source-interpolated final partial endpoint. No change to original roles or source geometry/rig/assets, no external runtime in B; not author complete original animation.',
'source_sha256':sha(S),'candidate_sha256':sha(p),'source_original_document_exact_except_appended_native_clip_accessors_views':True,'source_original_BIN_prefix_exact':True,'source_original_animations_exact':29,'portable_native_clip_name':NEW,'portable_native_clip_count':53,'upper_native_channels_and_samplers_exact_original_refs':43,'lower_native_channels':rows,'lower_native_shared_input_count':len(times),'total_copied_source_rows_each_lower':len(src),'lower_partial_endpoint_s':phase(g,U),'original_source_bytes':S.stat().st_size,'portable_source_bytes':p.stat().st_size,'elapsed_s':time.monotonic()-t0}
(D/'build-receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
