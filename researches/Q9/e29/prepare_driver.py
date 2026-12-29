"""Generate sanitized native driver only; no original source future free target trajectories."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from constants import *
sys.path.insert(0,str(CANON/'base/qa'))
from posed_glb import PosedGLB
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 start=time.monotonic();assert sha(SOURCE)==SOURCE_SHA;g=PosedGLB(SOURCE);sur={n:(node,p)for node,_,n,p in g.surfaces()};assert len(sur)==215
 panel_node,pan=sur[PANEL];Q=g.array(pan['attributes']['POSITION']);F=g.triangles(PANEL,pan);assert len(Q)==2652 and len(F)==4748;near,raw_shell=cKDTree(Q[:2*N]).query(Q);assert near.max()<2e-7
 row=(raw_shell%N)//W;lower=row<16;upper=~lower;midF=F[:2240];assert midF.max()<N;subF=midF[(midF<LOW).all(1)];assert len(subF)==1120
 midIds=np.arange(LOW);anchor=np.arange(14*W,17*W);mapping=np.load(ROOT/'private-trim-source-map.npz');initial={};fixed={}
 # Source initial native shape and source-owned trim map, independently known initial state.
 frame0={p.name:p for p in g.parts(clip=CLIP,time=FIRST/30)}
 initial[PANEL+'_P']=frame0[PANEL].points.copy()
 initial['mid']=(frame0[PANEL].points[:N]+frame0[PANEL].points[N:2*N])*.5
 initial['raw_shell']=raw_shell;initial['lower_raw']=lower;initial['midF']=subF;initial['anchors']=anchor
 for n in TRIMS:
  initial[n+'_P']=frame0[n].points.copy();initial[n+'_F']=frame0[n].triangles.copy();initial[n+'_face']=mapping[n+'_face'];initial[n+'_bary']=mapping[n+'_bary'];initial[n+'_affected']=mapping[n+'_affected']
 # Dynamic fixed context all nonbonded native owners and upper source panel outside neighboring anchor strip.
 parts=[];globalF=[];owner=[];offset=0
 for ni,(name,(node,p)) in enumerate(sur.items()):
  if name in OWNED and name!=PANEL:continue # actual generator-owned associated trim contacts evaluated separately.
  P=g.array(p['attributes']['POSITION']);f=g.triangles(name,p)
  if name==PANEL:
   # fixed upper panel triangles sufficiently beyond cut to avoid suppressing intended adjacent material.
   sel=(row[f]>=18).all(1);f=f[sel];ids=np.unique(f);f=np.searchsorted(ids,f)
  else:ids=np.arange(len(P))
  parts.append({'name':name,'ids':ids,'offset':offset,'n':len(ids)});globalF.append(f+offset);owner.append(np.full(len(f),ni,'i4'));offset+=len(ids)
 Fctx=np.asarray(np.vstack(globalF),'i4');Own=np.concatenate(owner)
 # Native actor raw posed context sampled exact at30Hz, float32 stored, no target free source P.
 C=np.lib.format.open_memmap(ROOT/'private-context.npy',mode='w+',dtype='f4',shape=(len(FRAMES),offset,3))
 A=np.zeros((len(FRAMES),len(anchor),3),'f8');U={PANEL:np.zeros((len(FRAMES),int(upper.sum()),3),'f8')}
 for n in TRIMS:
  a=initial[n+'_affected'];U[n]=np.zeros((len(FRAMES),int((~a).sum()),3),'f8')
 for i,f in enumerate(FRAMES):
  if time.monotonic()-start>300:raise SystemExit('STOP driver wall cap 300s')
  p=frame0 if i==0 else {q.name:q for q in g.parts(clip=CLIP,time=f/30)}
  X=p[PANEL].points;mid=(X[:N]+X[N:2*N])*.5;A[i]=mid[anchor];U[PANEL][i]=X[upper]
  for n in TRIMS:U[n][i]=p[n].points[~initial[n+'_affected']]
  for r in parts:
   n=r['name'];C[i,r['offset']:r['offset']+r['n']]=p[n].points[r['ids']]
  if i%20==0:print('known fixed context sample',f,len(FRAMES),time.monotonic()-start,flush=True)
 C.flush();np.savez_compressed(ROOT/'private-initial.npz',**initial);np.savez_compressed(ROOT/'private-driver.npz',anchors=A,ctxF=Fctx,ctxOwner=Own,**{n+'_upper':x for n,x in U.items()})
 rep={'source_sha256':SOURCE_SHA,'actual_frames':[FIRST,LAST],'exact_sample_count':len(FRAMES),'known_anchor_rows':[14,15,16],'anchor_mid_count':len(anchor),'initial_actual_source_target_frame':FIRST,'selected_lower_mid_V':LOW,'selected_mid_T':len(subF),'fixed_context_V':offset,'fixed_context_T':len(Fctx),'fixed_context_owner_count':len(parts),'context_names':[p['name']for p in parts],'source_free_future_target_P_excluded':True,'source_owned_affected_trim_future_P_excluded':True,'allowed_upper_context':True,'context_float32':True,'actual_driver_seconds':time.monotonic()-start,'private_files_sha256':{n:sha(ROOT/n)for n in ('private-context.npy','private-initial.npz','private-driver.npz')}}
 (ROOT/'driver-receipt.json').write_text(json.dumps(rep,indent=2)+'\n');print(json.dumps({k:v for k,v in rep.items()if k!='context_names'},indent=2),flush=True)
if __name__=='__main__':main()
