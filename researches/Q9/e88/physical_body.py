"""Exact strict bilateral leg material vs ordinary body/clothing only."""
from pathlib import Path
import sys,json
import numpy as np
from importlib import import_module
D=Path(__file__).resolve().parent;C=Path('ANIMAKE_LOCAL_PATHS/e88/p001');sys.path.insert(0,str(C/'base/qa'))
gate=import_module('equivalent-batched-crossing')
q=json.loads((D/'source-qualification.json').read_text());z=np.load(D/'private-affected-domain.npz')
dom={x['owner']:{k:z[x['private_token']+'_'+k]for k in ['I','first','ix','affected','selected']}for x in q['actual_selected_source_owners'] if x['owner']=='Legs/0'}
def values(parts):
 out={}
 for n,p in parts.items():
  if n in dom:
   d=dom[n];P=p.points[d['first']];F=d['I'];err=float(np.linalg.norm(p.points-P[d['ix']],axis=1).max()*1000)
   assert err<1e-6
   out[n]={'P':P,'F':F,'sel':d['selected'],'duplicate_world_max_mm':err}
  else:out[n]={'P':p.points,'F':p.triangles,'sel':np.zeros(len(p.triangles),bool),'duplicate_world_max_mm':0.}
 return out
def cross_direct(a,A,b,B):
 if not A.any()or not B.any():return np.empty((0,2),int),0
 va=a['P'][a['F'][A]].reshape(-1,3);lo=va.min(0);hi=va.max(0)
 if (b['P'].max(0)<lo).any()or (b['P'].min(0)>hi).any():return np.empty((0,2),int),0
 t=b['P'][b['F']];keep=B&((t.min(1)<=hi)&(t.max(1)>=lo)).all(1)
 if not keep.any():return np.empty((0,2),int),0
 x=gate.cross_batch(a['P'],a['F'],b['P'],b['F'],selected_a=A,selected_b=keep)
 return x,int(keep.sum())
def proper(parts):
 assert set(parts)=={'Legs/0','Torso/0','Coat/0'};data=values(parts);names=list(data);ret={};support=[];dups={}
 for k in dom:
  p=data[k];dups[k]=p['duplicate_world_max_mm'];ret[k+' self']=gate.exact_batch(p['P'],p['F'],p['sel'])
 for i,n in enumerate(names):
  a=data[n];A=a['sel']
  for k in names[i+1:]:
   b=data[k];B=b['sel']
   if not A.any()and not B.any():continue
   pairs=[];tested=0
   if A.any():
    x,c=cross_direct(a,A,b,np.ones(len(b['F']),bool));pairs.append(x);tested+=c
   if B.any():
    x,c=cross_direct(b,B,a,~A);pairs.append(x[:,::-1]);tested+=c
   s=np.unique(np.concatenate(pairs),axis=0) if pairs else np.empty((0,2),int)
   if tested:
    ret[n+' x '+k]=s
    support.append({'owner_pair':[n,k],'conservative_context_triangles':tested})
 return ret,{'actual_full_scene_native_owners':len(names),'deformation_compatible_duplicate_world_max_mm':dups,'preselected_self_owners':list(dom),'tested_cross_owner_pairs':support,'actual_proper_counts':{k:len(v)for k,v in ret.items()}}
