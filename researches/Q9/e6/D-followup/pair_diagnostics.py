"""Exact native local triangle separation measurements. No author garment target keys read."""
from pathlib import Path
import sys,json,numpy as np
D=Path(__file__).resolve().parent;ROOT=D.parent
sys.path.insert(0,str(ROOT))
from geometry import unit
PAIR=(297,2314)
def axes(A,B):
 ea=np.roll(A,-1,axis=0)-A;eb=np.roll(B,-1,axis=0)-B
 na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1]);x=np.vstack((na,nb,np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3),np.cross(na,ea),np.cross(na,eb),np.cross(nb,ea),np.cross(nb,eb)))
 l=np.linalg.norm(x,axis=1);return x[l>1e-12]/l[l>1e-12,None]
def signed_gap(A,B,n):
 a=A@n;b=B@n;return float(b.min()-a.max())
def sep(A,B):
 X=axes(A,B);X=np.vstack((X,-X));d=np.min(B@X.T,axis=0)-np.max(A@X.T,axis=0);j=int(np.argmax(d));return float(d[j]),X[j]
def main():
 canon=Path(sys.argv[1]);sys.path.insert(0,str(canon/'base/qa'))
 from posed_glb import PosedGLB
 from strict_crossing_gate import penetrating
 a=np.load(ROOT/'private/fit-input.npz');F=a['garment_F'];G=a['garment_P']*1000;ids=F[list(PAIR)];A,B=G[ids];v,n=sep(A,B);print('native rest pair',ids,'P',A,B,'gap',v,'direction',n,'min cross',flush=True)
 C=PosedGLB(ROOT/'C-followup/private/C.glb');M=np.load(ROOT/'C-followup/private/C-raw-map.npz')['garment_raw'];_,ix=np.unique(M,return_index=True)
 rows=[]
 for nm,cl,moment in [('rest',None,0.),('bendhalf','Bend',.5),('bend','Bend',1.),('sidehalf','Side',.5),('side','Side',1.)]:
  def get(weights):
   p=next(q.points for q in C.parts(morphs=dict(zip(['Chest_L','Spine_L'],weights)),clip=cl,time=moment) if q.name=='garment/0')[ix]*1000
   return p[ids]
  x,y=get((0,0));g,n0=sep(x,y)
  # Positional plane chosen from true neutral pose pair, not C morph nor actual source garment shape.
  if np.dot(n0,n)<0: print('opposed neutral direction!',nm)
  for v in [(0,0),(.5,0),(1,0),(0,.5),(0,1),(.35,.65),(.65,.35),(1,1),(.2,.8),(.8,.2),(.8,.8)]:
   A1,B1=get(v);g1,n1=sep(A1,B1);strict=bool((penetrating(A1[None],B1[None])|penetrating(B1[None],A1[None]))[0])
   rr={'pose':nm,'weights':list(v),'neutral_gap_mm':g,'neutral_plane':n0.tolist(),'neutral_plane_gap_mm':signed_gap(A1,B1,n0),'rest_plane_gap_mm':signed_gap(A1,B1,n),'SAT_max_margin_mm':g1,'SAT_axis_dot_neutral':float(n1@n0),'strict_cross':strict}
   rows.append(rr)
 print('rest edges distances pair',np.linalg.norm(A[:,None]-B[None],axis=2))
 for q in rows:
  if q['pose'] in ('side','sidehalf'):
   print(q['pose'],q['weights'],'neutral',round(q['neutral_gap_mm'],6),'plane gap',round(q['neutral_plane_gap_mm'],6),'SAT',round(q['SAT_max_margin_mm'],6),'axis',round(q['SAT_axis_dot_neutral'],3),q['strict_cross'])
 (D/'pair-diagnostics.json').write_text(json.dumps({'pair':list(PAIR),'raw_face_vertices':ids.tolist(),'neutral_rest_margin_mm':v if False else sep(A,B)[0],'neutral_rest_axis':n.tolist(),'rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
