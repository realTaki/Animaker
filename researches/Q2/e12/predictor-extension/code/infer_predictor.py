"""Frozen CPU-only two-view depth predictor. RGB only, no geometry/masks."""
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',required=True,type=Path)
 ap.add_argument('--rgb',required=True,type=Path,nargs=2)
 ap.add_argument('--output',required=True,type=Path)
 a=ap.parse_args(); out=a.output;out.mkdir(exist_ok=False)
 assert sha(a.model)==P['model']['export_sha256']
 assert [sha(x) for x in a.rgb]==P['source_rgb_sha']
 assert ort.__version__=='1.20.1'
 opts=ort.SessionOptions(); opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
 opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
 start=time.perf_counter()
 s=ort.InferenceSession(str(a.model),sess_options=opts,providers=['CPUExecutionProvider'])
 load=time.perf_counter()-start
 assert s.get_providers()==['CPUExecutionProvider']
 inp=s.get_inputs();outs=s.get_outputs()
 assert len(inp)==1 and inp[0].type=='tensor(float)' and len(outs)==1
 rows=[]
 for k,x in enumerate(a.rgb):
  t=time.perf_counter(); im=Image.open(x).convert('RGB');assert im.size==(640,640)
  v=np.asarray(im.resize((518,518),Image.Resampling.BICUBIC),np.float32)/np.float32(255.)
  v=(v-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32); v=np.ascontiguousarray(v.transpose(2,0,1)[None])
  t1=time.perf_counter(); raw=np.asarray(s.run([outs[0].name],{inp[0].name:v})[0]).squeeze();t2=time.perf_counter()
  assert raw.shape==(518,518) and np.isfinite(raw).all() and raw.dtype==np.float32
  d=np.asarray(Image.fromarray(raw).resize((320,320),Image.Resampling.BILINEAR),dtype=np.float32)
  assert np.isfinite(d).all(); o=out/f'depth-{k:02d}.npz';np.savez_compressed(o,raw=raw,depth=d)
  rows.append(dict(input_sha256=sha(x),raw_shape=list(raw.shape),raw_min=float(raw.min()),raw_p10=float(np.quantile(raw,.1)),raw_p90=float(np.quantile(raw,.9)),raw_max=float(raw.max()),model_seconds=t2-t1,total_seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,path=o.name,sha256=sha(o)))
  print(json.dumps(rows[-1]),flush=True)
 r=dict(protocol_sha256=sha(ROOT/'protocol.json'),infer_source_sha256=sha(Path(__file__)),model_sha256=sha(a.model),model_bytes=a.model.stat().st_size,model_spec=P['model'],runtime_version=ort.__version__,provider=s.get_providers(),session_seconds=load,input_name=inp[0].name,output_name=outs[0].name,input_contract=inp[0].shape,output_contract=outs[0].shape,rows=rows,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 (out/'receipt.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
 print('INFERENCE',sha(out/'receipt.json'),flush=True)
if __name__=='__main__':main()
