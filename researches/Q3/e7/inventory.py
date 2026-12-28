"""Source-only HJT hair material connected-component census; no coordinate export."""
import argparse,json,hashlib,pathlib,numpy as np
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name,p):
 j=json.loads(p.read_text())
 if name=='Lumine':
  z=next(x for x in j if x['name']=='Body');return np.array(z['vertices']),np.array(z['triangles'])[np.array(z['triMaterial'])==0]
 if name in ['Keqing','Ayaka']:
  z=next(x for x in j if 'hair material' in x['name']);return np.array(z['V']),np.array(z['F'])
 z=next(x for x in j if x['name']=='Body');rec=json.loads((p.parent/'private-component-receipt.json').read_text());g=next(x for x in rec['objects']if x['name']=='Body')['groups'][0]['components'];ids=np.concatenate([c['triangle_indices']for c in g]);return np.array(z['P']),np.array(z['I'])[ids]
def components(p,f,mode):
 used,fi=np.unique(f,return_inverse=True);p=p[used];f=fi.reshape(-1,3)
 if mode!='indices':
  p,inv=np.unique(p if mode=='exact'else np.round(p,7),axis=0,return_inverse=True);f=inv[f]
 par=np.arange(len(p))
 def root(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 for a,b,c in f:par[root(b)]=root(a);par[root(c)]=root(a)
 lab=np.array([root(i)for i in range(len(p))]);ans=[]
 for i in np.unique(lab[f[:,0]]):
  F=f[lab[f[:,0]]==i];P=p[np.unique(F)];lo=P.min(0);hi=P.max(0)
  # all five existing source assets share the verified world axes/face band.
  # Rows here are independently visible optical iris/glints and Fischl's actual eyepatch, not tiny-hair removal.
  optical=bool(lo[2]>=1.35 and hi[2]<=1.41 and lo[1]<=-.082 and hi[1]<=-.080 and np.max(abs(P[:,0]))<.075)
  ans.append((len(F),len(P),optical,float(hi[2]-lo[2])))
 return sorted(ans,reverse=True)
def census(data):
 out={}
 for name,p in data.items():
  P,F=read(name,p);raw=components(P,F,'indices');exact=components(P,F,'exact');rounded=components(P,F,'round')
  n=[x for x in exact if not x[2]]
  out[name]=dict(source_array_sha256=digest(p),hair_material_triangles=len(F),raw_index_islands=len(raw),exact_position_islands=len(exact),rounded_1e7m_islands=len(rounded),observed_optical_or_eyepatch_islands=sum(x[2]for x in exact),non_eye_islands=len(n),non_eye_triangle_counts=[x[0]for x in n],large_vertical_span_ge_100mm_count=sum(x[3]>=.1 for x in n))
 return out
if __name__=='__main__':
 a=argparse.ArgumentParser()
 for k in ['Barbara','Lumine','Fischl','Keqing','Ayaka']:a.add_argument('--'+k.lower(),type=pathlib.Path,required=True)
 a.add_argument('--out',type=pathlib.Path,required=True);b=a.parse_args();out=census({k:getattr(b,k.lower())for k in ['Lumine','Barbara','Fischl','Keqing','Ayaka']})
 b.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
