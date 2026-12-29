"""Frozen evaluator of actual original native source, private context and actual ordinary GLBs."""
import json,sys,hashlib,time,importlib.util,collections
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
import render
D=Path(__file__).resolve().parent;R=Path(sys.argv[1]);E14=Path(sys.argv[2]);sys.path.insert(0,str(R/'base/qa'));sys.path.insert(0,str(E14))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
spec=importlib.util.spec_from_file_location('ds',E14/'evaluate-recover.py');ds=importlib.util.module_from_spec(spec);spec.loader.exec_module(ds)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def top(P,F):
 e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]);E,iv,ct=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
 ar=np.linalg.norm(np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]),axis=1);sg=np.bincount(iv,weights=np.where(e[:,0]<e[:,1],1,-1));vol=np.einsum('ij,ij->i',P[F[:,0]],np.cross(P[F[:,1]],P[F[:,2]])).sum()/6
 return {'T':len(F),'V':len(P),'Euler':len(P)-len(E)+len(F),'boundary':int((ct==1).sum()),'nonmanifold':int((ct>2).sum()),'bad_winding':int(((ct==2)&(sg!=0)).sum()),'degenerate':int((ar<1e-12).sum()),'signed_volume_mm3':float(vol*1e9)}
def section_centroid(P,F,y):
 t=P[F];z=t[:,:,1]-y;seg=[]
 for i in np.flatnonzero((z.min(1)<0)&(z.max(1)>0)):
  pts=[]
  for a,b in [(0,1),(1,2),(2,0)]:
   if z[i,a]*z[i,b]<0:pts.append(t[i,a]+(t[i,b]-t[i,a])*(-z[i,a]/(z[i,b]-z[i,a])))
  if len(pts)==2:seg.append(pts)
 if not seg:return None
 raw=np.asarray(seg).reshape(-1,3);_,ii,rv=np.unique(np.rint(raw/1e-6),axis=0,return_index=True,return_inverse=True);p=raw[ii];e=rv.reshape(-1,2);adj=collections.defaultdict(list)
 for a,b in e:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
 if any(len(a)!=2 for a in adj.values()):return None
 loop=[min(adj)]
 for _ in range(len(adj)):
  n=next((r for r in adj[loop[-1]]if len(loop)==1 or r!=loop[-2]),None)
  if n is None:return None
  if n==loop[0]:break
  if n in loop:return None
  loop.append(n)
 if len(loop)!=len(adj):return None
 q=p[loop][:,[0,2]];n=np.roll(q,-1,axis=0);z=q[:,0]*n[:,1]-n[:,0]*q[:,1];area=z.sum()
 if abs(area)<1e-12:return None
 return ((q+n)*z[:,None]).sum(0)/(3*area)
def phase(P,F,truth,s,ys,axis):
 a=[];b=[];valid=[]
 for i,y in enumerate(ys):
  x=section_centroid(truth[0],truth[1],y);z=section_centroid(P,F,y);center=np.array([1.,s[i]])@axis
  if x is None or z is None:continue
  x=x-center;z=z-center
  if min(np.linalg.norm(x),np.linalg.norm(z))<.003:continue
  a.append(np.arctan2(x[1],x[0]));b.append(np.arctan2(z[1],z[0]));valid.append(i)
 if len(valid)<2:return {'qualified':len(valid),'total':len(s),'mean_wrapped_phase_deg':None,'turn_error':None,'source_turns':None,'candidate_turns':None}
 a,b=np.array(a),np.array(b);ta=(np.unwrap(a)[-1]-np.unwrap(a)[0])/(2*np.pi);tb=(np.unwrap(b)[-1]-np.unwrap(b)[0])/(2*np.pi)
 return {'qualified':len(valid),'total':len(s),'mean_wrapped_phase_deg':float(np.mean(abs((a-b+np.pi)%(2*np.pi)-np.pi))*180/np.pi),'turn_error':float(abs(ta-tb)),'source_turns':float(ta),'candidate_turns':float(tb),'max_qualified_station_index_gap':int(np.max(np.diff(valid)))}
def gap(src):
 y,x=np.where(src);q=np.c_[x,y]
 # True source negative space within source mask's convex hull, minus uncertain near-boundary 2px.
 hull=q[ConvexHull(q).vertices];im=Image.new('1',(src.shape[1],src.shape[0]));ImageDraw.Draw(im).polygon([tuple(map(int,v))for v in hull],fill=1)
 return binary_erosion(np.asarray(im),iterations=2)&~binary_dilation(src,iterations=2)
def main():
 start=time.monotonic();cfg=json.load(open(D/'observation/packet.json'));span,S=cfg['span_m'],cfg['res'];A=np.load(D/'source-private.npz');P,F=A['P'],A['F'];ctxP,ctxF,ctx=A['context_P'],A['context_F'],A['context_ID'];E=D/'evaluation';E.mkdir()
 src=exact(P,F,np.ones(len(F),bool));pc=cross_exact(P,F,ctxP,ctxF);C=collections.Counter(map(int,ctx[pc[:,1]]));np.savez_compressed(E/'source-physical-private.npz',self_pairs=src,context_pairs=pc)
 res={'scope':'Actual isolated closed native Karyl spiral; private actual source/derivative data. Rest-only, no whole groom, no braid, no motion or independent artist acceptance. Source contact legacy counted; visible gap is intrahull projected negative space, not recovered hidden volume.','source':{'topology':top(P,F),'actual_strict_self':len(src),'actual_context_pairs':len(pc),'context_families':dict(C)},'candidate_freeze_sha':sha(D/'candidate-freeze.sha256'),'arms':{}}
 masks=[];gaps=[]
 for i,v in enumerate(cfg['held_views']):
  a,cl,wi,_=render.render(P,F,*v,span,S);masks.append(a);gaps.append(gap(a))
  for mode,im in [('mask',a.astype('u1')*255),('clay',cl),('wire',wi),('gap',gaps[-1].astype('u1')*255)]:Image.fromarray(im).save(E/f'source-{i}-{mode}.png')
 o=np.load(D/'observations-private.npz');s=np.linspace(.50,.94,32);ys=float(o['y0'])+(float(o['y1'])-float(o['y0']))*s;axis=o['phase_axis']
 for k in 'AB':
  g=PosedGLB(D/(k+'.glb'));p=g.doc['meshes'][0]['primitives'][0];q=np.asarray(g.array(p['attributes']['POSITION']),float);f=g.array(p['indices']).reshape(-1,3).astype(int);arr=np.load(D/f'{k}-geometry-private.npz');assert np.array_equal(q,arr['P'].astype('f4'))and np.array_equal(f,arr['F']);assert np.isfinite(g.array(p['attributes']['NORMAL'])).all();assert np.array_equal(g.parts()[0].points,q)
  pa=exact(q,f,np.ones(len(f),bool));px=cross_exact(q,f,ctxP,ctxF);ctr=collections.Counter(map(int,ctx[px[:,1]]));v={'actual_native_geometry_exact':True,'topology':top(q,f),'actual_strict_self':len(pa),'actual_context_pairs':len(px),'context_families':dict(ctr),'new_context_families':sorted(set(ctr)-set(C)),'surface':ds.surface(P,F,q,f,20261229),'phase':phase(q,f,(P,F),s,ys,axis),'views':[]}
  for i,a in enumerate(cfg['held_views']):
   mask,cl,wi,_=render.render(q,f,*a,span,S);x=ds.score(masks[i],mask);x['source_gap_pixels']=int(gaps[i].sum());x['gap_preservation']=float((gaps[i]&~mask).sum()/gaps[i].sum())if gaps[i].any()else 1.;v['views'].append(x)
   for mode,im in [('mask',mask.astype('u1')*255),('clay',cl),('wire',wi)]:Image.fromarray(im).save(E/f'{k}-{i}-{mode}.png')
  tt=v['topology'];ph=v['phase'];io=[x['IoU']for x in v['views']];gg=[x['gap_preservation']for x in v['views']]
  gate={'same_closed_budget':tt['T']==960 and tt['Euler']==2 and not any(tt[z]for z in ('boundary','nonmanifold','bad_winding','degenerate')) and tt['signed_volume_mm3']>0,'mean_held_IoU':float(np.mean(io))>=.85,'worst_held_IoU':min(io)>=.75,'source_RMS':v['surface']['source_to_candidate_RMS_mm']<=8,'geometric_normal':v['surface']['mean_normal_deg']<=35,'held_gap':float(np.mean(gg))>=.95,'self_and_context_source_relative':len(pa)<=len(src) and len(px)<=len(pc) and not v['new_context_families'],'phase_coverage_and_error':ph['qualified']>= math.ceil(.8*32) and ph['mean_wrapped_phase_deg']<=25 and ph['turn_error']<=.5}
  v['gates']={'criteria':gate,'count':sum(gate.values()),'total':len(gate),'all_pass':all(gate.values()),'mean_IoU':float(np.mean(io)),'min_IoU':float(min(io)),'mean_gap_preservation':float(np.mean(gg)),'mean_contour_px':float(np.mean([q['symmetric_contour_px']for q in v['views']]))}
  np.savez_compressed(E/f'{k}-physical-private.npz',P=q,F=f,self_pairs=pa,context_pairs=px);res['arms'][k]=v;print(k,v['gates'],v['surface'],v['phase'],'pairs',len(pa),len(px),flush=True)
 a,b=[res['arms'][k]for k in 'AB'];aa=a['phase']['mean_wrapped_phase_deg'];bb=b['phase']['mean_wrapped_phase_deg'];q={'phase_improvement_10pct':aa is not None and bb is not None and bb<=.9*aa,'no_mean_IoU_regression_over_.01':b['gates']['mean_IoU']>=a['gates']['mean_IoU']-.01,'no_RMS_regression_over_1mm':b['surface']['source_to_candidate_RMS_mm']<=a['surface']['source_to_candidate_RMS_mm']+1,'no_absolute_contact_regression':b['actual_strict_self']<=a['actual_strict_self'] and b['actual_context_pairs']<=a['actual_context_pairs'] and set(b['context_families'])<=set(a['context_families']),'B_absolute_pass':b['gates']['all_pass']}
 res['comparison']={'criteria':q,'count':sum(q.values()),'total':len(q),'all_pass':all(q.values())};res['seconds']=time.monotonic()-start;save(E/'result.json',res);print(res['source'],res['comparison'],flush=True)
import math
if __name__=='__main__':main()
