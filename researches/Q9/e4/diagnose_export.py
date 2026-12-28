"""Descriptive metadata diagnosis after immutable primary; no changing exact gate."""
from pathlib import Path
import argparse,json,numpy as np,collections
from run_native import read
from evaluate import glb,world
def diff(a,b,k='',nums=None,others=None):
 if nums is None:nums=[];others=[]
 if isinstance(a,dict) and isinstance(b,dict):
  for x in sorted(set(a)|set(b)):
   if x not in a or x not in b:others.append(k+'/'+x)
   else:diff(a[x],b[x],k+'/'+x,nums,others)
 elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
  for i,(x,y)in enumerate(zip(a,b)):diff(x,y,k+'/'+str(i),nums,others)
 elif a!=b:
  if isinstance(a,(float,int))and isinstance(b,(float,int))and not isinstance(a,bool)and not isinstance(b,bool):nums.append((k,abs(float(a)-float(b))))
  else:others.append(k)
 return nums,others
def summary(a,b):
 n,o=diff(a,b)
 return {'numericPathCount':len(n),'maxNumericAbsDelta':max([x[1]for x in n],default=0),'nonnumericPathCount':len(o),'nonnumericExamples':o[:10]}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--head',type=Path,required=True);ap.add_argument('--rig',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();r={}
 for key,p in [('head',a.head),('rig',a.rig)]:
  src,_=read(p);dst,_=read(a.out/f'{key}-direct-export.glb')
  r[key]={k:summary(src[k],dst[k]) for k in ['materials','nodes']}
  raw=json.loads((a.out/f'stock-{key}-readback.json').read_text());s=raw['source'];t=raw['output']
  r[key]['browserGeometrySkinAndMorphExact']=all({k:v for k,v in x.items()if k!='materials'}=={k:v for k,v in y.items()if k!='materials'}for x,y in zip(s['meshes'],t['meshes'])) and len(s['meshes'])==len(t['meshes'])
  r[key]['browserMaterialFields']=summary([x['materials']for x in s['meshes']],[x['materials']for x in t['meshes']])
  w,u=world(src),world(dst);r[key]['worldMatrixMaxAbs']=max(float(np.abs(w[i]-u[i]).max())for i in w)
 result=json.loads((a.out/'result.json').read_text());r['proxy']={'allWorldGeomAttributesExact':all(x['worldMatrixMaxAbs']==0 and all(v['attributeKeysExact']and v['attributesExact'] and v['indexExact']for v in x['primitives'])for x in result['exports']['proxy']['nodes'])}
 (a.out/'export-diagnosis.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
if __name__=='__main__':main()
