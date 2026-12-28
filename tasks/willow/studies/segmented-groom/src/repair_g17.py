"""Local physical clearance correction on original G17 semantic hair clumps.
Only previously observed strict collision bands are edited. Root, tip, global
crown, topology, UV and fixed pigment are immutable. Ordinary geometric
intersection counts, not target views, choose the least-cost local displacement.
No claim that a strict count is itself visual acceptance.
"""
import os
import hashlib,json,time
from pathlib import Path
import numpy as np
import sys
P=Path(__file__).resolve().parent.parent;D=P/'dist';sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as gate
q=json.loads((D/'groom-G17.json').read_text());m=q['meshes'];author=json.loads((D/'groom-G17-authoring.json').read_text());a=author['parts'];source=json.loads(Path(os.environ['WILLOW_HEAD_MESH']).read_text());head=[(np.asarray(t['P'],float),np.asarray(t['F'],int).reshape(-1,3))for t in source]
name={x['name'].split()[0]:i for i,x in enumerate(m)}
F=[np.asarray(x['F'],int).reshape(-1,3)for x in m];P0=[np.asarray(x['P'],float)for x in m];V=[x.copy() for x in P0]
def fade(s,t,z):
 k=np.clip((z-s)/(t-s),0,1);return k*k*(3-2*k)
def weights(v,band):
 l,h,j,k=band;w=fade(l,h,v[:,1])*(1-fade(j,k,v[:,1]));w[[0,-1]]=0;return w
# Actual G17 strict witness Y support, clump-specific: narrow U3/R1
# lower contact and separate shoulder/temple/ear curl intersections. All
# original G17 shapes are baseline (do not undo prior C/T corrections).
bands={name[k]:v for k,v in {'S1':[1.507,1.539,1.678,1.690],'S2':[1.535,1.575,1.680,1.690],'C1':[1.52,1.539,1.587,1.642],'T1':[1.53,1.565,1.590,1.667],'T2':[1.55,1.583,1.640,1.671],'U3':[1.38,1.405,1.420,1.445]}.items()};deltas={i:np.zeros(3)for i in bands}
W={i:weights(P0[i],b)for i,b in bands.items()}
def cross(p,f,q,g):
 ta=p[f];tb=q[g];lo=np.maximum(ta.min((0,1)),tb.min((0,1)));hi=np.minimum(ta.max((0,1)),tb.max((0,1)))
 if (lo>hi).any():return 0
 ia=np.where(((ta.max(1)>=lo)&(ta.min(1)<=hi)).all(1))[0];ib=np.where(((tb.max(1)>=lo)&(tb.min(1)<=hi)).all(1))[0]
 if not len(ia)or not len(ib):return 0
 return len(gate.cross_exact(p,f[ia],q,g[ib]))
def local(i,v):return [cross(v,F[i],p,F[j]) if i!=j else 0 for j,p in enumerate(V)]
def selfc(i,v):return len(gate.exact(v,F[i],np.ones(len(F[i]),bool)))
def headc(i,v):return sum(cross(v,F[i],p,f)for p,f in head)
def penalty(d):return 2*np.dot(d,d)/(.01**2)
start=time.monotonic();rows=[];n_eval=0
# From the G17 exact additional repair bands, retain original front taper.
# Explicit candidate control offsets, bound <=30mm. 0 remains a candidate.
# All moves are physical, use no target silhouette or idea of known source pose.
for round in range(2):
 for c in ['U3','S1','S2','C1','T1','T2']:
  i=name[c];old=deltas[i].copy();base=local(i,V[i]);olds=selfc(i,V[i]);best=(sum(base)+penalty(old),old.copy(),base,olds);trials=[]
  # Prioritize expected directional separation, plus opposite directions as
  # conservative alternatives; reject head penetration and self worsening.
  dirs=[]
  if c.startswith('R'):dirs=[(0,-1),(.5,-1),(-.5,-1),(.5,0),(-.5,0)]
  elif c.startswith('U'):dirs=[(0,1),(.65,1),(-.65,1),(.8,0),(-.8,0),(0,-.7)]
  else:dirs=[(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)]
  cand=[np.zeros(3),old]
  for x,z in dirs:
   v=np.array([x,0.,z]);v/=np.linalg.norm(v)
   for r in [.008,.016,.024,.030]:cand.append(v*r)
  # Different directions at exactly equal budgets are compared solely on real
  # geometry. The existing candidate and explicit unchanged option are included.
  seen=set()
  for d in cand:
   key=tuple(np.round(d,7))
   if key in seen:continue
   seen.add(key);n_eval+=1;v=P0[i]+W[i][:,None]*d;g=local(i,v);score=sum(g)+penalty(d)
   if score>=best[0]-1e-8:continue
   s=selfc(i,v)
   if s>olds:continue
   h=headc(i,v)
   if h:continue
   best=(score,d.copy(),g,s)
  _,d,g,s=best;V[i]=P0[i]+W[i][:,None]*d;deltas[i]=d
  rows.append({'round':round+1,'part':c,'before_local_pairs':sum(base),'after_local_pairs':sum(g),'old_delta_m':old.tolist(),'new_delta_m':d.tolist(),'self_before':olds,'self_after':s,'head_pairs':headc(i,V[i]),'tested':len(seen),'changed_pair_counts':{m[j]['name']: [int(x),int(y)] for j,(x,y)in enumerate(zip(base,g)) if x!=y}})
  print(c,'round',round+1,'pairs',sum(base),'->',sum(g),'offset',np.round(d,4),'self',olds,'->',s,flush=True)
for i in bands:
 p=V[i];assert np.array_equal(p[0],np.asarray(m[i]['root'])) and np.array_equal(p[-1],np.asarray(m[i]['tip']));m[i]['P']=p.tolist();a[i]['localized_clearance_repair']={'band_support_y_m':bands[i],'offset_m':deltas[i].tolist(),'root_and_tip_exact':True,'source':'real G17 pairwise physical intersections; bounded deterministic local clearance candidate search with exact head/self guards' }
q['schema']='willow-segmented-groom.v13';q['design']+=' G18 bounded deterministic local clearance correction of specifically witnessed intersecting clumps, fixed crown/tips and topology.';author['source']=q['design'];out=D/'groom-G18.json';out.write_text(json.dumps(q,separators=(',',':'))+'\n');(D/'groom-G18-authoring.json').write_text(json.dumps(author,indent=2)+'\n');rec={'baseline_sha256':hashlib.sha256((D/'groom-G17.json').read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'elapsed_s':time.monotonic()-start,'evaluated_local_controls':n_eval,'max_displacement_m':.03,'rounds':rows,'notes':'Targeted real pairwise clearance search only; count cannot establish visible likeness. Original topology, root+tip, UV/color and fixed materials unchanged. No camera-dependent modification.'};(D/'repair-G18-receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print('complete',rec['elapsed_s'],n_eval)
