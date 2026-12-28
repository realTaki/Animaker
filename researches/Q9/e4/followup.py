"""Bounded post-primary actual renderer diagnostics, not changes to frozen primary gates."""
from pathlib import Path
import argparse,json,subprocess,hashlib,time,io,base64,signal
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from run_native import read,write,script
from evaluate import iou,read_img
P=Path(__file__).resolve().parent
def inverse_aces(srgb):
 y=(np.asarray(srgb,float)/255)**2.2
 a=2.51-2.43*y;b=.03-.59*y
 return (-b+np.sqrt(b*b+.56*a*y))/(2*a)
def make_emissive(src,dest):
 j,b=read(src);old=j.copy();n=len(b);strength=8.
 for mi in [0,3]:
  m=j['materials'][mi];assert 'KHR_materials_unlit'in m['extensions'];bt=m['pbrMetallicRoughness']['baseColorTexture'];oldtex=j['textures'][bt['index']];im=j['images'][oldtex['source']];v=j['bufferViews'][im['bufferView']];start=v.get('byteOffset',0)
  a=np.array(Image.open(io.BytesIO(b[start:start+v['byteLength']])).convert('RGB'))
  rgb=np.uint8(np.round(np.clip(inverse_aces(a)/strength,0,1)**(1/2.2)*255))
  f=io.BytesIO();Image.fromarray(rgb).save(f,format='PNG');tex=f.getvalue();off=len(b);b+=tex;b+=b'\0'*((-len(b))%4)
  j['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(tex)});j['images'].append({'mimeType':'image/png','bufferView':len(j['bufferViews'])-1});j['textures'].append({'sampler':oldtex['sampler'],'source':len(j['images'])-1})
  m['pbrMetallicRoughness']={'baseColorFactor':[0,0,0,1],'metallicFactor':1,'roughnessFactor':1}
  m['emissiveFactor']=[1,1,1];m['emissiveTexture']={'index':len(j['textures'])-1};m['extensions']={'KHR_materials_emissive_strength':{'emissiveStrength':strength}}
 j['extensionsUsed'].append('KHR_materials_emissive_strength');j['buffers'][0]['byteLength']=len(b);write(dest,j,b)
 q,buf=read(dest);orig,ob=read(src)
 assert buf[:n]==ob and q['nodes']==orig['nodes'] and q['meshes']==orig['meshes'] and q['accessors']==orig['accessors']
 assert all(q['materials'][i]==v for i,v in enumerate(orig['materials']) if i not in [0,3])
 return hashlib.sha256(dest.read_bytes()).hexdigest()
def mcp(exe,out):
 rec=[];start=time.perf_counter();cmd=[str(exe),'--engine','node','--asset-dir',str(out/'assets'),'mcp']
 with (out/'mcp-node.stderr').open('wb')as log:
  proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,bufsize=1)
  try:
   def rpc(id,method,params):
    q={'jsonrpc':'2.0','id':id,'method':method,'params':params};t=time.perf_counter()
    proc.stdin.write(json.dumps(q)+'\n');proc.stdin.flush()
    signal.alarm(40)
    try:s=proc.stdout.readline()
    finally:signal.alarm(0)
    if not s:raise RuntimeError('MCP closed stdio')
    a=json.loads(s);assert a.get('id')==id
    return a,time.perf_counter()-t
   init,secs=rpc(1,'initialize',{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'local-animake-q9e4','version':'1'}})
   proc.stdin.write(json.dumps({'jsonrpc':'2.0','method':'notifications/initialized'})+'\n');proc.stdin.flush()
   for i in range(8):
    op=out/f'{i:02d}-mask-mcp-node.png';args={'inputPath':str(out/f'{i:02d}-mask.js'),'outputPath':str(op),'view':'camera','grid':False,'annotations':False,'width':280,'height':350}
    got,sec=rpc(10+i,'tools/call',{'name':'three_live_render','arguments':args})
    if got.get('error')or got.get('result',{}).get('isError')or not op.is_file():
     # Save structured diagnostic without embedding huge image payload.
     rec.append({'index':i,'seconds':sec,'error':str(got)[:2500]});break
    zz=read_img(op);R,G,B=np.moveaxis(zz,-1,0);mask=(R-G>=76)&(R-B>=76)
    ref=read_img(out/f'{i:02d}-native-mask.png')[:,:,0]>127
    rec.append({'index':i,'seconds':sec,'maskIouVsColdBoa':iou(mask,ref),'pngExactVsColdBoa':hashlib.sha256(op.read_bytes()).hexdigest()==hashlib.sha256((out/f'{i:02d}-mask.png').read_bytes()).hexdigest(),'rgbExactVsColdBoa':bool(np.array_equal(zz,read_img(out/f'{i:02d}-mask.png')))})
  except Exception as e:rec.append({'error':repr(e)})
  finally:
   try:proc.stdin.close();proc.wait(timeout=4)
   except Exception:proc.terminate();proc.wait(timeout=10)
 return {'mode':'single local persistent MCP process, engine node, same 8 mask scenes/size/flags','totalSeconds':time.perf_counter()-start,'rows':rec}
def main():
 a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--cli',required=True,type=Path);a=a.parse_args();out=a.out.resolve();exe=a.cli.resolve()
 cfg=json.loads((P/'config.json').read_text());cams=json.loads((out/'cameras.json').read_text());assert hashlib.sha256(exe.read_bytes()).hexdigest()==cfg['official']['linuxAarch64Sha256']
 src=out/'assets/willow-color.glb';assert hashlib.sha256(src.read_bytes()).hexdigest()==cfg['input']['headSha256'];digest=make_emissive(src,out/'assets/willow-emissive.glb')
 # Frozen diagnostic four views front/back plus two pitched. No tuning to observed held pixels.
 rows=[];stock=read_img(out/'stock.png')
 for i in [0,3,6,7]:
  sc=out/f'{i:02d}-emissive.js';sc.write_text(script('emissive',cams[i],cfg))
  q=out/f'{i:02d}-emissive.png';p=subprocess.run([str(exe),'--asset-dir',str(out/'assets'),'render',str(sc),'--view','camera','--width','280','--height','350','-o',str(q)],capture_output=True,timeout=30);assert p.returncode==0,p.stderr
  ref=stock[:350,i*280:(i+1)*280]
  m=read_img(out/f'{i:02d}-stock-mask.png')[:,:,0]>127;m&=read_img(out/f'{i:02d}-native-mask.png')[:,:,0]>127;m=binary_erosion(m,iterations=2)
  # Source fixed pigment plateaus: exact stock pixel within 2 RGB units of either frozen palette.
  c0=np.array([246,231,215]);c1=np.array([224,189,169]);flat=m&((np.abs(ref-c0).max(2)<=2)|(np.abs(ref-c1).max(2)<=2))
  r={'index':i,'flatStockSkinPixels':int(flat.sum())}
  for label,nn in [('oldNative',read_img(out/f'{i:02d}-color.png')),('emissiveNative',read_img(q))]:
   x=np.abs(ref-nn);r[label]={'wholeInteriorMae':float(x[m].mean()),'flatPlateauMae':float(x[flat].mean()),'flatPlateauP95':float(np.percentile(x[flat],95))}
  rows.append(r)
 signal.signal(signal.SIGALRM,lambda *a:(_ for _ in ()).throw(TimeoutError('MCP response timeout')))
 result={'scope':'Descriptive post-primary diagnostic. View-only derivative of texture materials0/3; original source, positions, indices, normals, UVs unchanged. Inverse fixed source-code ACES + gamma 2.2, HDR strength8; no RGB fit. Plateaus sampled from same stock fixed colors, not full head validation.','derivedSha256':digest,'emissiveRows':rows,'engine':mcp(exe,out)}
 (out/'followup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
