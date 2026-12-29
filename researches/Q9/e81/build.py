"""Export only one new target clip. Same 182 authored source times + original target
Step sampler values with exact time-scale change. No source target ideal pose."""
from retarget import *
import struct,copy
t0=time.monotonic();s=Role(S,True);q=Role(T,False)
assert SHA(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
assert SHA(T)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476'
keys=s.g.clip_keys(SRC_CLIP);duration=s.g.clip_length(SRC_CLIP);assert len(keys)==182
raw=T.read_bytes();jlen=struct.unpack_from('<I',raw,12)[0];original=json.loads(raw[20:20+jlen]);oldbin=raw[28+jlen:];assert oldbin==q.g.file.bin
cs=[task(s,q,float(tm))for tm in keys]
all_r={}
for arm in 'AB':
    tick=time.monotonic();doc=copy.deepcopy(original);buf=bytearray(oldbin);clip=copy.deepcopy(q.g.clip(TARGET_CONTEXT));clip['name']=NEW_CLIP
    def append(x,typ,extrema=False):
        x=np.ascontiguousarray(x,'<f4');buf.extend(b'\0'*(-len(buf)%4));offset=len(buf);buf.extend(x.tobytes())
        vid=len(doc['bufferViews']);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':x.nbytes})
        ac={'bufferView':vid,'componentType':5126,'count':len(x),'type':typ}
        if extrema:ac.update(min=x.reshape(len(x),-1).min(0).tolist(),max=x.reshape(len(x),-1).max(0).tolist())
        idx=len(doc['accessors']);doc['accessors'].append(ac);return idx
    retimed={}
    for smp in clip['samplers']:
        old=smp['input']
        if old not in retimed:retimed[old]=append(q.g.array(old).ravel()*duration/q.g.clip_length(TARGET_CONTEXT),'SCALAR',True)
        smp['input']=retimed[old]
    shared=append(keys,'SCALAR',True)
    selected=[]
    for k in 'lr':
        qs=np.array([retarget(c[k],q,k,arm)for c in cs]);assert qs.shape==(182,3,4)
        for i in range(1,len(qs)):qs[i,np.sum(qs[i-1]*qs[i],axis=1)<0]*=-1
        for j,n in enumerate(q.arm[k]):
            output=append(qs[:,j],'VEC4');idx=len(clip['samplers']);clip['samplers'].append({'input':shared,'output':output,'interpolation':'LINEAR'})
            clip['channels'].append({'sampler':idx,'target':{'node':n,'path':'rotation'}})
            selected.append({'node_id':n,'node_name':q.g.nodes[n]['name'],'output':output,'times':shared})
    assert len(clip['channels'])==11 and len(selected)==6
    doc['animations'].append(clip);doc['buffers'][0]['byteLength']=len(buf);same=copy.deepcopy(doc);same['animations'].pop();same['buffers'][0]['byteLength']=original['buffers'][0]['byteLength'];same['bufferViews']=same['bufferViews'][:len(original['bufferViews'])];same['accessors']=same['accessors'][:len(original['accessors'])];assert same==original
    j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode();j+=b' '*(-len(j)%4);buf+=b'\0'*(-len(buf)%4);p=D/f'private-{arm}.glb';size=12+8+len(j)+8+len(buf);p.write_bytes(struct.pack('<4sII',b'glTF',2,size)+struct.pack('<I4s',len(j),b'JSON')+j+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
    o=PosedGLB(p);assert o.file.bin[:len(oldbin)]==oldbin and o.doc['animations'][:-1]==original['animations']
    assert np.array_equal(o.array(shared).ravel(),keys)
    assert all(np.array_equal(o.array(new).ravel(),(q.g.array(old).ravel()*duration/q.g.clip_length(TARGET_CONTEXT)).astype('<f4'))for old,new in retimed.items())
    all_r[arm]={'candidate_sha256':SHA(p),'original_prefix_exact':True,'original_document_unchanged_except_added_animation_accessors_views':True,'original_native_clips':len(original['animations']),'new_clip_channels':len(clip['channels']),'source_original_key_count':len(keys),'unchanged_target_context_output_refs':all(c['output']==a['output']for c,a in zip(q.g.clip(TARGET_CONTEXT)['samplers'],clip['samplers'])),'retimed_target_context_inputs':retimed,'new_arm_rotations':selected,'bytes':p.stat().st_size,'elapsed_s':time.monotonic()-tick}
out={'scope':'Shared actual source native semantic pose and target original Step context; A mapped source segment directions, B exact two-bone normalized wrist task with same mapped source pole and anatomical roll; all source target finger local context unchanged, not a true target author motion','source_sha256':SHA(S),'target_sha256':SHA(T),'duration_s':duration,'arms':all_r,'elapsed_s':time.monotonic()-t0}
(D/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
