"""Source-only actual neutral and left contact qualification + subset parity, no Right target poses."""
from pathlib import Path
import sys,json,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,candidates,cross_exact
from physical import gate,values,proper,dom
m=PosedGLB(C/'dist/pilot/anime-pilot-quad.glb');parts={p.name:p for p in m.parts(clip='Helm_Loop',time=0)};data=values(parts)
par={'scope':'actual neutral genuine source selected 256 faces per affected owner, compare base exact candidate and proper pair arrays to same predicate batched. Cross real Torso/Coat actual context. No Right target read.','self':{},'cross':{}}
masks={}
for n in dom:
 a=data[n];ids=np.flatnonzero(a['sel']);sel=np.zeros(len(a['F']),bool);sel[ids[np.linspace(0,len(ids)-1,256,dtype=int)]]=True;masks[n]=sel
 st=time.monotonic();c0=candidates(a['P'],a['F'],sel);p0=exact(a['P'],a['F'],sel);old=time.monotonic()-st;st=time.monotonic();c1=gate.collect(a['P'],a['F'],sel);p1=gate.exact_batch(a['P'],a['F'],sel);new=time.monotonic()-st
 assert np.array_equal(c0,c1)and np.array_equal(p0,p1);par['self'][n]={'candidate_pairs':len(c0),'proper_pairs':len(p0),'base_seconds':old,'batch_seconds':new,'exact_arrays':True};print(n,par['self'][n],flush=True)
for n,k in [('Torso/0','Coat/0'),('Coat/0','Torso/0')]:
 a,b=data[n],data[k];sel=masks[n];q0=a['P'][a['F'][sel]].reshape(-1,3);lo=q0.min(0);hi=q0.max(0);t=b['P'][b['F']];keep=((t.min(1)<=hi)&(t.max(1)>=lo)).all(1);ia=np.flatnonzero(sel);ib=np.flatnonzero(keep);cut=len(ia);F0=np.vstack((a['F'][ia],b['F'][ib]+len(a['P'])));P0=np.vstack((a['P'],b['P']))
 st=time.monotonic();cp=candidates(P0,F0,np.arange(len(F0))<cut);cp=cp[(cp[:,0]<cut)&(cp[:,1]>=cut)];cp=np.column_stack((ia[cp[:,0]],ib[cp[:,1]-cut]));p0=cross_exact(a['P'],a['F'],b['P'],b['F'],selected_a=sel,selected_b=keep);old=time.monotonic()-st
 st=time.monotonic();c1=gate.collect(a['P'],a['F'],sel,b['P'],b['F'],keep);p1=gate.cross_batch(a['P'],a['F'],b['P'],b['F'],selected_a=sel,selected_b=keep);new=time.monotonic()-st
 assert np.array_equal(cp,c1)and np.array_equal(p0,p1);par['cross'][n+' x '+k]={'context_T':int(keep.sum()),'candidate_pairs':len(cp),'proper_pairs':len(p0),'base_seconds':old,'batch_seconds':new,'exact_arrays':True};print(n,k,par['cross'][n+' x '+k],flush=True)
(D/'source-equivalent-contact-parity.json').write_text(json.dumps(par,indent=2)+'\n')
rows=[];ids=[]
for c,t in [('Helm_Loop',0.),('Helm_Left',3.)]:
 st=time.monotonic();parts={p.name:p for p in m.parts(clip=c,time=t)};p,r=proper(parts);row={'source_input_clip':c,'source_input_exact_key_time':t,'seconds':time.monotonic()-st,**r};rows.append(row);ids.append({'clip':c,'time':t,'pairs':{k:v.tolist()for k,v in p.items()}});print(row,flush=True)
 (D/'source-context-qualification.json').write_text(json.dumps({'scope':'actual authorized source neutral and actual authored Left input on original source rig/geometry only. Genuine source proper inherited contact; no Right target/held evaluated.','rows':rows},indent=2)+'\n')
 (D/'private-source-contact-ids.json').write_text(json.dumps(ids,separators=(',',':'))+'\n')
