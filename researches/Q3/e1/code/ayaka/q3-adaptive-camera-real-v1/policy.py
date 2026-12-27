"""Prospective camera policy: only current observed marker visibility and camera rows; no source IO."""
import numpy as np
from photometry import camera
def rank_ready(W):
 return len(W)>=6 and np.linalg.matrix_rank(W)==3 and np.linalg.cond(W)<=5
def choose(roster,obs):
 assert 4<=len(obs)<8 and [v['angle']for v in obs[:4]]==[[0,0],[90,0],[180,0],[270,0]]
 mids=[45,135,225,315]
 used={v['angle'][0]for v in obs[4:]}
 counts={p:sum(v['angle'][1]==p for v in obs)for p in [-30,30]}
 viable=[(y,p)for y in mids if y not in used for p in [-30,30]if counts[p]<2]
 D=np.array([v['camera'][2]for v in obs]);scores=[]
 for ang in viable:
  cam=camera(*ang);d=cam[2];A=cam[:2];theta=np.degrees(np.arccos(np.clip(D@d,-1.,1.)));ww=np.exp(-theta**2/(2*50**2));u=1/(1+ww.sum());score=0.
  for name in roster:
   visible=np.array([name in v['marks']for v in obs]);n=int(visible.sum())
   W=np.concatenate([np.asarray(v['camera'])[:2]for v,m in zip(obs,visible)if m],axis=0)if n else np.empty((0,3))
   ready=rank_ready(W);before=.1*np.eye(3)+W.T@W;after=before+A.T@A
   g=float(np.linalg.slogdet(after)[1]-np.linalg.slogdet(before)[1]);prob=float((1+ww[visible].sum())/(2+ww.sum()))
   weight=n+1 if n<3 else (.1 if ready else 2.)
   bonus=1 if n==2 and rank_ready(np.concatenate([W,A],axis=0)) else 0
   score+=prob*weight*(g+bonus)+.2*u*int(n<3 or not ready)
  scores.append({'angle':list(ang),'score':float(score)})
 scores.sort(key=lambda s:(-s['score'],s['angle'][0],s['angle'][1]))
 assert scores
 return scores[0]['angle'],scores
