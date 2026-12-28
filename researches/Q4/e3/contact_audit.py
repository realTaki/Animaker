#!/usr/bin/env python3
"""Post-freeze diagnostic: actual exported GLB endpoint, source-invariance and crown-contact audit."""
import argparse,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from run import CFG,ARMS,WS,PIV,decoded,read_glb,source,sha,dump

def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--gate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=a.out;r=json.loads((d/'result.json').read_text());free=json.loads((d/'freeze.json').read_text());assert sha(a.source)==CFG['source_sha256'] and sha(a.gate)==CFG['strict_gate_sha256'];assert sha(d/'freeze.json')==r['freeze_sha256'];assert all(sha(d/f'{arm}.glb')==free[arm]['sha256'] for arm in ARMS)
 f=importlib.util.spec_from_file_location('gate',a.gate);gate=importlib.util.module_from_spec(f);f.loader.exec_module(gate);S=source(a.source)
 # Actual native animation sampler values, not in-memory intended values. The point is declared pre-fit.
 p0=np.array(CFG['incisor_match_mm'])*.001;ends={}
 for arm in ['B','C','D']:
  g,A=read_glb(d/f'{arm}.glb');idx=next(i for i,n in enumerate(g['nodes']) if n['name']=='JawPivot');ch=next(c for c in g['animations'][0]['channels'] if c['target']['node']==idx);val=A(g['animations'][0]['samplers'][ch['sampler']]['output']).astype(float);tr=np.array(g['nodes'][idx]['translation']);kind=ch['target']['path']
  if kind=='translation':q=p0-tr+val[1]
  else:
   qv=val[1]/np.linalg.norm(val[1]);x=qv[0];w=qv[3];rot=np.array([[1,0,0],[0,1-2*x*x,-2*w*x],[0,2*w*x,1-2*x*x]]);q=(p0-tr)@rot.T+tr
  ends[arm]={'path':kind,'endpoint_mm':(q*1000).tolist()}
 err=float(np.linalg.norm(np.asarray(ends['B']['endpoint_mm'])-ends['C']['endpoint_mm']));assert err<.001,err
 out={'scope':'Post-freeze crown contact classification; preserved original arm/metrics. Root-facing tooth facets defined by the top/bottom 50% of height at rest (all three facet vertices in root half); all other tooth facets plus whole tongue considered exposed. Direct raw strict pairs, no exemptions or claim same as a full skin/motion rig.','result_sha256':sha(d/'result.json'),'freeze_sha256':sha(d/'freeze.json'),'actual_native_incisor_endpoint_mm':ends,'linear_hinge_endpoint_difference_mm':err,'arms':{}}
 for arm in ['B','C','D']:
  m0=decoded(d/f'{arm}.glb',0);ids=[];root=[];F=[];off=0
  for i,m in enumerate(m0):
   arr=m['V'];f=m['F'];F.append(f+off);off+=len(arr);ids.extend([i]*len(f));
   if i==1:away=(arr[:,1]*1000>=CFG['mm']['upper_center_y'])
   elif i==2:away=(arr[:,1]*1000<=CFG['mm']['lower_center_y'])
   else:away=np.zeros(len(arr),bool)
   root.extend(np.all(away[f],axis=1))
  ids=np.array(ids);root=np.array(root);F=np.concatenate(F);rows=[]
  for i,w in enumerate(WS):
   ms=decoded(d/f'{arm}.glb',w);V=np.concatenate([m['V'] for m in ms]);pair=gate.exact(V,F,ids>0);m=(ids[pair[:,0]]==0)&(ids[pair[:,1]]>0);hit=pair[m];cc=hit[:,1];parts={}
   for j,k in enumerate(['Upper teeth','Lower teeth','Tongue'],1):
    p=cc[ids[cc]==j];parts[k]={'all':len(p),'exposed':int(np.sum(~root[p])),'root_half':int(np.sum(root[p]))}
   total=sum(x['all'] for x in parts.values());assert total==r['arms'][arm]['rows'][i]['oral_head'];rows.append({'w':w,'parts':parts,'exposed_total':sum(x['exposed'] for x in parts.values()),'all':total})
  out['arms'][arm]={'max_exposed':max(q['exposed_total'] for q in rows),'max_raw':max(q['all'] for q in rows),'rows':rows};print(arm,out['arms'][arm]['max_raw'],out['arms'][arm]['max_exposed'],flush=True)
 dump(d/'contact-audit.json',out);print('actual endpoint difference',err,'mm')
if __name__=='__main__':main()
