"""Run exact approved Three-Live release on hash-pinned role assets, local only."""
from pathlib import Path
import argparse,hashlib,json,struct,subprocess,time,math,os,shutil
import numpy as np
from PIL import Image
P=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def read(path):
 b=Path(path).read_bytes();n,k=struct.unpack_from('<II',b,12);assert b[:4]==b'glTF' and k==0x4e4f534a;j=json.loads(b[20:20+n]);m,k=struct.unpack_from('<II',b,20+n);assert k==0x004e4942;return j,b[28+n:28+n+m]
def write(path,j,b):
 raw=json.dumps(j,separators=(',',':')).encode();raw+=b' '*((-len(raw))%4)
 Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(raw)+len(b))+struct.pack('<II',len(raw),0x4e4f534a)+raw+struct.pack('<II',len(b),0x004e4942)+b)
def linear(x):return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
def make_variant(src,dest,mode,clay):
 j,b=read(src)
 for m in j['materials'][:]: 
  if mode=='mask':m.clear();m.update({'name':'red ID','pbrMetallicRoughness':{'baseColorFactor':[1,0,0,1],'metallicFactor':0,'roughnessFactor':1},'emissiveFactor':[1,0,0],'doubleSided':False,'alphaMode':'OPAQUE'})
  else:m.clear();m.update({'name':'neutral clay','pbrMetallicRoughness':{'baseColorFactor':[linear(int(clay[i:i+2],16)/255) for i in [0,2,4]]+[1],'metallicFactor':0,'roughnessFactor':.88},'doubleSided':False,'alphaMode':'OPAQUE'})
 j['extensionsUsed']=[x for x in j.get('extensionsUsed',[]) if x!='KHR_materials_unlit']
 write(dest,j,b)
 z,bb=read(dest);orig,_=read(src)
 assert bb==b and orig['accessors']==z['accessors'] and orig['nodes']==z['nodes'] and orig['meshes']==z['meshes']
def gen_camera(cfg,source):
 d=cfg['camera'];a=json.loads(source.read_text())['camera'];rots=[dict(a[str(f)],pitch=0,frame=f) for f in cfg['input']['frames']]+[dict(x,frame=None) for x in d['extra']]
 for q in rots:
  yaw=math.radians(q['yaw']);pitch=math.radians(q['pitch']);right=np.array([math.cos(yaw),0,-math.sin(yaw)])
  target=np.array(d['target'])-right*q['shiftX']*d['orthoHeightReference']/d['height'];eye=target+d['distance']*np.array([math.sin(yaw)*math.cos(pitch),math.sin(pitch),math.cos(yaw)*math.cos(pitch)])
  q['target']=target.tolist();q['eye']=eye.tolist();q['fov']=math.degrees(2*math.atan(d['orthoHeightReference']/(2*d['distance'])))
 return rots
def script(mode,cam,cfg):
 lights=cfg['lights'];v=cfg['camera']
 def xyz(a):return ','.join(format(i,'.17g') for i in a)
 return f"""const scene=new THREE.Scene();
const root=new THREE.Group();root.name='Willow original';
root.userData.asset={{id:'willow-{mode}',fit:'none',anchor:'origin'}};scene.add(root);
const camera=new THREE.PerspectiveCamera({cam['fov']},{v['width']/v['height']},.1,1000);
camera.position.set({xyz(cam['eye'])});camera.lookAt({xyz(cam['target'])});
scene.add(new THREE.HemisphereLight({xyz(lights['hemi'])}));
const key=new THREE.DirectionalLight({xyz(lights['key'][:2])});key.position.set({xyz(lights['key'][2:])});scene.add(key);
const fill=new THREE.DirectionalLight({xyz(lights['fill'][:2])});fill.position.set({xyz(lights['fill'][2:])});scene.add(fill);
"""
def run(args, label,out,exe,records,max_sec=180):
 t=time.perf_counter();p=subprocess.run([str(exe),*map(str,args)],capture_output=True,timeout=max_sec);secs=time.perf_counter()-t
 (out/(label+'.stdout')).write_bytes(p.stdout);(out/(label+'.stderr')).write_bytes(p.stderr)
 records[label]={'argv':list(map(str,args)),'returncode':p.returncode,'seconds':secs};print(label,p.returncode,round(secs,3),flush=True)
 return p
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--head',type=Path,required=True);ap.add_argument('--rig',type=Path,required=True);ap.add_argument('--bad',type=Path,required=True);ap.add_argument('--cli',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 a=ap.parse_args();cfg=json.loads((P/'config.json').read_text());ip=cfg['input'];exe=a.cli.resolve();assert sha(exe.read_bytes())==cfg['official']['linuxAarch64Sha256']
 for key,q in [('headSha256',a.head),('rigSha256',a.rig),('crossingPositiveSha256',a.bad),('sourceCameraSha256',a.source/'continuous-base-source-observations.json')]:assert sha(q.read_bytes())==ip[key]
 for i,f in enumerate(ip['frames']):
  assert sha((a.source/f'source-bare-{f}.jpg').read_bytes())==ip['sourceRgbSha256'][i]
  assert sha((a.source/f'base-source-mask-f{f}.png').read_bytes())==ip['sourceMaskSha256'][i]
 out=a.out.resolve();out.mkdir(exist_ok=False,parents=True);assets=out/'assets';assets.mkdir()
 shutil.copyfile(a.head,assets/'willow-color.glb')
 for mode in ['clay','mask']:make_variant(a.head,assets/f'willow-{mode}.glb',mode,cfg['clayHex'])
 camera=gen_camera(cfg,a.source/'continuous-base-source-observations.json');(out/'cameras.json').write_text(json.dumps(camera,indent=2)+'\n')
 records={}
 for i,c in enumerate(camera):
  for mode in ['color','clay','mask']:
   sc=out/f'{i:02d}-{mode}.js';sc.write_text(script(mode,c,cfg))
   args=['--asset-dir',assets,'render',sc,'--view','camera','--width',280,'--height',350,'-o',out/f'{i:02d}-{mode}.png']
   assert run(args,f'{i:02d}-{mode}',out,exe,records).returncode==0
   if i==cfg['repeat']['cameraIndex']:
    args[-1]=out/f'{i:02d}-{mode}-repeat.png';assert run(args,f'{i:02d}-{mode}-repeat',out,exe,records).returncode==0
 front=out/'00-color.js'
 assert run(['--asset-dir',assets,'render',front,'--view','camera','--height',350,'--reference',a.source/'base-source-mask-f0.png','-o',out/'native-reference.png'],'reference-front',out,exe,records).returncode==0
 for i in range(len(camera)):
  assert run(['--asset-dir',assets,'validate',out/f'{i:02d}-color.js','--json'],f'camera-validate-{i:02d}',out,exe,records).returncode==0
 for label,glb in [('head',a.head),('bad',a.bad),('rig',a.rig)]:
  v=run(['validate',glb,'--json'],f'validate-{label}-strict',out,exe,records)
  if v.returncode or not json.loads(v.stdout).get('valid',False):run(['--limits-profile','web','validate',glb,'--json'],f'validate-{label}-web',out,exe,records)
 for label,glb in [('head',a.head),('rig',a.rig)]:
  c=run(['convert',glb,'-o',out/f'{label}-direct-export.glb'],f'convert-{label}-strict',out,exe,records)
  if c.returncode:run(['--limits-profile','web','convert',glb,'-o',out/f'{label}-direct-export.glb'],f'convert-{label}-web',out,exe,records)
 assert run(['--asset-dir',assets,'convert',front,'-o',out/'head-proxy-export.glb'],'convert-head-proxy',out,exe,records).returncode==0
 tests=[('joined-eye',a.head,'R actual inner-lid ring','R actual sclera region'),('opposite-iris',a.head,'R actual iris region','L actual iris region'),('bad-cheek',a.bad,'Front cheek lock -1 solid','Actual neutral cranium')]
 for label,glb,x,y in tests:run(['measure',glb,'--from',x,'--to',y,'--json'],f'measure-{label}',out,exe,records)
 (out/'native-run-receipt.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':main()
