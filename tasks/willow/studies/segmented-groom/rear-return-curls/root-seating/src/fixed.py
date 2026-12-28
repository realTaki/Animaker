"""Update only the target native U3 POSITION/NORMAL and attachment metadata in the exact fixed-pigment original."""
import copy,json,struct
from pathlib import Path
import numpy as np
from build import read_glb,accessor,named,sha,D
A=D/'willow-segmented-G42-fixed-pigment.glb';B=D/'willow-segmented-G43.glb';q,buf=read_glb(A);n,nb=read_glb(B);base=copy.deepcopy(q);old_buf=bytes(buf)
name='U3 right underlayer';old,p=named(q,name);new,r=named(n,name)
receipts={}
for k in ['POSITION','NORMAL']:
 u,v=p['attributes'][k],r['attributes'][k];oldval=accessor(q,buf,u);newval=accessor(n,nb,v);assert oldval.shape==newval.shape and oldval.dtype==newval.dtype
 changed=np.flatnonzero(np.any(oldval!=newval,axis=1)).tolist();oldval[:]=newval
 q['accessors'][u].update({k:n['accessors'][v][k] for k in ('min','max')})
 receipts[k]={'accessor':u,'changed_vertices':changed}
assert receipts['POSITION']['changed_vertices']==[0]
old['extras']['root']=new['extras']['root']
# Check every bit outside the two target accessor buffer views.
allowed=np.zeros(len(buf),bool)
for rec in receipts.values():
 a=base['accessors'][rec['accessor']];v=base['bufferViews'][a['bufferView']];i=v.get('byteOffset',0);allowed[i:i+v['byteLength']]=True
assert np.array_equal(np.frombuffer(old_buf,np.uint8)[~allowed],np.frombuffer(buf,np.uint8)[~allowed])
# All primitive bindings, UVs, materials, textures, images and nodes (except the exact root) remain identical.
assert all(base[k]==q[k] for k in base if k not in ['accessors','nodes'])
for i,(a,b) in enumerate(zip(base['nodes'],q['nodes'])):
 if a!=b:assert a.get('extras',{}).get('originalName')==name and {**a,'extras':{**a['extras'],'root':b['extras']['root']}}==b
js=json.dumps(q,separators=(',',':')).encode();js+=b' '*((-len(js))%4)
out=D/'willow-segmented-G43-fixed-pigment.glb';out.write_bytes(struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(buf))+struct.pack('<II',len(js),0x4e4f534a)+js+struct.pack('<II',len(buf),0x004e4942)+buf)
(D/'fixed-receipt.json').write_text(json.dumps({'original_fixed_sha':sha(A),'new_native_sha':sha(B),'new_fixed_sha':sha(out),'only_accessors':receipts,'all_non_target_binaries_exact':True,'material_texture_image_bindings_exact':True},indent=2)+'\n')
print(sha(out),receipts)
