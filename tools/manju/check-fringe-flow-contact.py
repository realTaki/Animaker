"""Actual changed hair solids vs all existing hair/head and garment surfaces.
Scoped pair totals include intentional old overlap; report exact before/after
pair changes and new face/cloth penetrations. No camera or invisible waiver."""
import argparse,json,sys,numpy as np
from pathlib import Path
from collections import Counter
p=argparse.ArgumentParser();p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('--check',action='store_true');a=p.parse_args()
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'base/qa'));from strict_crossing_gate import exact
A=json.loads((a.before/'mesh-audit-input.json').read_text());B=json.loads((a.after/'mesh-audit-input.json').read_text());H=json.loads((a.after/'head-geometry.json').read_text());G=json.loads((a.after/'garment-geometry.json').read_text())
assert A['F']==B['F'] and A['names']==B['names']
assert (a.before/'head-geometry.json').read_bytes()==(a.after/'head-geometry.json').read_bytes()
assert (a.before/'garment-geometry.json').read_bytes()==(a.after/'garment-geometry.json').read_bytes()
ix=[i for i,(p,q) in enumerate(zip(A['P'],B['P'])) if p!=q];assert ix
allowed={'right long lock','principal sweep','slim returning fork','splayed far fringe','last right narrow wisp'}
assert set(A['names'][i] for i in ix)<=allowed
changes=[]
for i in ix:
 p,q=np.array(A['P'][i]),np.array(B['P'][i]);d=q-p;m=np.any(d!=0,axis=1);f=np.asarray(B['F'][i],int);t=q[f]
 assert p.shape==q.shape and np.array_equal(p[:12],q[:12]) and np.array_equal(p[-2],q[-2])
 if A['names'][i]!='last right narrow wisp':assert np.array_equal(p[-14:],q[-14:])
 assert np.all(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>1e-12)
 changes.append(dict(i=i,name=A['names'][i],positions=len(p),changed_rows=int(m.sum()),max_delta_H=float(np.linalg.norm(d,axis=1).max()),bounds=[p[m].min(0).tolist(),p[m].max(0).tolist()]))
print('changed',changes,flush=True)
def run(D):
 V=[];F=[];L=[];loc=[];off=0
 for i,(p,f) in enumerate(zip(D['P'],D['F'])):
  p=np.array(p);f=np.array(f,int);V.append(p);F.append(f+off);L.extend([i]*len(f));loc.extend(range(len(f)));off+=len(p)
 V.append(np.array(H['vertices']));f=np.array(H['faces'],int);F.append(f+off);L.extend([-1]*len(f));loc.extend(range(len(f)));off+=len(V[-1])
 for j,g in enumerate(G):
  v=np.array(g['P']);f=np.array(g['F'],int);V.append(v);F.append(f+off);L.extend([-2-j]*len(f));loc.extend(range(len(f)));off+=len(v)
 V=np.concatenate(V);F=np.concatenate(F);T=V[F];L=np.asarray(L);R=exact(V,F,np.isin(L,ix));own=R[L[R[:,0]]==L[R[:,1]]];cross=R[L[R[:,0]]!=L[R[:,1]]]
 name=lambda i:D['names'][i] if i>=0 else 'HEAD' if i==-1 else 'CLOTH:'+G[-2-i]['name']
 count=lambda R:dict(Counter(' / '.join(sorted([name(L[i]),name(L[j])])) for i,j in R))
 visible=(T[:,:,1].max(1)>.29)&(T[:,:,1].min(1)<.77)&(abs(T[:,:,0]).min(1)<.45)&(T[:,:,2].max(1)>.17)
 roi=cross[visible[cross[:,0]]&visible[cross[:,1]]]
 print('self',len(own),'all cross',len(cross),'front',len(roi),'head',sum(v for k,v in count(cross).items() if 'HEAD' in k),'cloth',sum(v for k,v in count(cross).items() if 'CLOTH' in k),flush=True)
 def tuples(R):
  return sorted([sorted([(name(L[i]),loc[i]),(name(L[j]),loc[j])]) for i,j in R])
 return dict(self=int(len(own)),full=count(cross),front=count(roi),full_total=len(cross),front_total=len(roi),full_pairs=tuples(cross),front_pairs=tuples(roi))
out={'changes':changes,'before':run(A),'after':run(B),'scope':'Selected true changed physical hair pieces against all hair/head/13 primary garments; strict noncoplanar interior intersection diagnostic; front y .29..77, |x|<.45, z>.17; old overlapping root/layers not waived'}
for k in ['full_pairs','front_pairs']:
 before={tuple(map(tuple,x)) for x in out['before'][k]};after={tuple(map(tuple,x)) for x in out['after'][k]};print(k,'new',len(after-before),'removed',len(before-after),flush=True)
out['after']['self']=int(out['after']['self']);(a.after/'fringe-flow-contacts.json').write_text(json.dumps(out,indent=2))
for k in sorted(set(out['before']['full'])|set(out['after']['full'])):
 b=out['before']['full'].get(k,0);n=out['after']['full'].get(k,0);v=out['before']['front'].get(k,0);w=out['after']['front'].get(k,0)
 if b!=n or v!=w:print(k,b,n,'front',v,w)

if a.check:
 before,after=out['before'],out['after']
 def garment(q):return {tuple(map(tuple,t)) for t in q['full_pairs'] if any('CLOTH:' in p[0] for p in t)}
 assert not after['self'] and not any(n for k,n in after['full'].items() if 'HEAD' in k)
 assert garment(before)==garment(after),'Changed pre-existing garment contact tuples'
 assert after['full_total']<before['full_total'] and after['front_total']<before['front_total']
 assert not after['full'].get('principal sweep / slim returning fork',0),'Previously separated principal/fork crossed'
