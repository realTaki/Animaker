"""Exact earlier native exporter, append a common real rig test clip to each copy."""
import sys,json,hashlib,struct,shutil,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;O=Path(sys.argv[1]);sys.path.insert(0,str(O));import export
export.D=D
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def append(inp,out):
 b=inp.read_bytes();magic,v,n=struct.unpack_from('<4sII',b);ln,k=struct.unpack_from('<II',b,12);assert (magic,v,n,k)==(b'glTF',2,len(b),0x4e4f534a)
 j=json.loads(b[20:20+ln]);off=20+ln;sz,ty=struct.unpack_from('<II',b,off);assert ty==0x004e4942;buf=bytearray(b[off+8:off+8+sz]);oldbuf=bytes(buf)
 idx=next(i for i,n in enumerate(j['nodes'])if n['name']=='LowerLeg_L');q=j['nodes'][idx]['rotation'];angles=[0,30,60,90,110,0];times=[0,.3,.6,.9,1.1,2.2];vals=np.asarray([(Rotation.from_quat(q)*Rotation.from_euler('x',a,degrees=True)).as_quat()for a in angles],'<f4')
 def add(x,t):
  x=np.ascontiguousarray(x,dtype='<f4');buf.extend(b'\0'*((-len(buf))%4));i=len(j['bufferViews']);j['bufferViews'].append({'buffer':0,'byteOffset':len(buf),'byteLength':x.nbytes});buf.extend(x.tobytes());z={'componentType':5126,'bufferView':i,'count':len(x),'type':t}
  if t=='SCALAR':z.update({'min':[float(x.min())],'max':[float(x.max())]})
  a=len(j['accessors']);j['accessors'].append(z);return a
 ti=add(times,'SCALAR');qi=add(vals,'VEC4');j['animations'].append({'name':'Knee_L_native_diagnostic_110','samplers':[{'input':ti,'output':qi,'interpolation':'LINEAR'}],'channels':[{'sampler':0,'target':{'node':idx,'path':'rotation'}}]})
 assert bytes(buf[:len(oldbuf)])==oldbuf;buf.extend(b'\0'*((-len(buf))%4));j['buffers'][0]['byteLength']=len(buf);js=json.dumps(j,separators=(',',':')).encode();js+=b' '*((-len(js))%4);out.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(js)+len(buf))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(buf),b'BIN\0')+buf)
 return {'old_GLTF_sha':sha(inp),'new_GLTF_sha':sha(out),'old_buffer_prefix_exact':True,'prior_clip_count':len(j['animations'])-1,'actual_clip_name':j['animations'][-1]['name'],'actual_angles_deg':angles,'actual_times_s':times}
start=time.monotonic();res={}
# Original native geometry exact from previous source copy, all old attributes and clips unchanged.
res['source']=append(O/'PC-original-copy.glb',D/'source.glb')
shutil.copyfile(O/'PC-original-copy-lineage.npz',D/'source-lineage.npz')
for k in 'AB':
 q=export.make(k+'-pre','PC',D/(k+'-selection.npz'));q['native_clip_append']=append(D/(k+'-pre.glb'),D/(k+'.glb'));shutil.copyfile(D/(k+'-pre-lineage.npz'),D/(k+'-lineage.npz'));res[k]=q
res['seconds']=time.monotonic()-start
(D/'export-receipt-private.json').write_text(json.dumps(res,indent=2)+'\n');print({k:{'new_GLTF_sha':v['native_clip_append']['new_GLTF_sha']if 'native_clip_append'in v else v['new_GLTF_sha']}for k,v in res.items()if k!='seconds'})
