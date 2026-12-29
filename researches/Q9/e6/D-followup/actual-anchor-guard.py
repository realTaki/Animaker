"""Reporting-only exported D source-independent C bound-triangle gap, unchanged .500mm threshold."""
import sys,json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parent;sys.path.insert(0,str(Path(sys.argv[1])/'base/qa'));sys.path.insert(0,str(R));sys.path.insert(0,str(R/'C-followup'))
from posed_glb import PosedGLB
from local_control import prepare
from geometry import bind_rest,frame
from evaluate_d import SHAPES,C_FRESH,FRESH,POSES,AXES
z=prepare(Path(sys.argv[1]));r=z['region'];i,b,_,_=bind_rest(z['P'],z['F'],z['G']);out=[]
models={'C':PosedGLB(R/'C-followup/private/C.glb'),'D':PosedGLB(D/'private/D.glb')}
maps={k:np.load(p/'private'/f'{k}-raw-map.npz')for k,p in [('C',R/'C-followup'),('D',D)]}
first={k:{p:np.unique(v[p+'_raw'],return_index=True)[1]for p in ('body','garment')}for k,v in maps.items()}
for sn,v in (SHAPES|C_FRESH|FRESH).items():
 fresh=sn in FRESH
 roster=[('rest',None,0.),('bend75','Bend',.75),('side25','Side',.25),('side75','Side',.75)]if fresh else [(pn,clip,.5 if sn in C_FRESH else 1.)for pn,clip in POSES.items()]
 for pn,clip,t in roster:
  rec={'shape':sn,'weights':list(v),'pose':pn,'fresh':fresh}
  for k,m in models.items():
   p={q.name.split('/')[0]:q.points for q in m.parts(morphs=dict(zip(AXES,v)),clip=clip,time=t if clip else 0)}
   bp=p['body'][first[k]['body']]*1000;g=p['garment'][first[k]['garment']]*1000
   tri=bp[z['F'][i[r]]];anchor=np.einsum('ni,nij->nj',b[r],tri);normal=frame(tri)[:,:,2];gap=((g[r]-anchor)*normal).sum(1)
   rec[k]={'min_bound_anchor_gap_mm':float(gap.min()),'below_point5_count':int((gap<.5-1e-6).sum())}
  out.append(rec)
summary={scope:{k:min(x[k]['min_bound_anchor_gap_mm']for x in out if x['fresh']==fresh)for k in ('C','D')}for scope,fresh in [('historical',False),('fresh',True)]}
(D/'actual-anchor-guard.json').write_text(json.dumps({'scope':'Actual exported native C/D bound-triangle source-independent gap; original .500 mm preflight guard unchanged, separate source-relative held G4','summary':summary,'rows':out},indent=2)+'\n');print(summary)
