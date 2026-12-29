from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
p=argparse.ArgumentParser();p.add_argument('--held',action='store_true');p.add_argument('--native',default='outer-order/willow-v8.glb');p.add_argument('--output',default='crescent/measured-training.json');arg=p.parse_args()
A=Path(D/arg.native);m=PosedGLB(A);P=next(x.points for x in m.parts()if x.name=='Willow hair v2 | Cheek curl | viewer-right flared hook/0')
meta=next(x for x in json.load(open(D/'run/new-hair-meshes-v5b.json'))if x['name']=='Cheek curl | viewer-right flared hook')
ts=np.array(meta['railStations']);rings=P[:len(ts)*8].reshape(-1,8,3);G=rings[:,2].copy();G[-1]=(rings[-1,0]+rings[-1,4])/2
T=np.gradient(G,ts,axis=0);T/=np.linalg.norm(T,axis=1,keepdims=True)
source=json.load(open(D/'crescent/source-boundaries.json'));ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')))
frames=source['training']+(source['held']if arg.held else [])
cams={int(f):Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],size=(c['pixels'][1],c['pixels'][0]))for f,c in ct['cameras'].items()}
def intersections(q,n,poly):
 r=[]
 for i,(a,b)in enumerate(zip(poly[:-1],poly[1:])):
  K=np.column_stack([n,a-b])
  if abs(np.linalg.det(K))<1e-9:continue
  d,s=np.linalg.solve(K,a-q)
  if -1e-7<=s<=1+1e-7:r.append((float(d),int(i),float(s)))
 return sorted(r,key=lambda d:abs(d[0]))
out=[]
for i,st in enumerate(ts):
 if i<6 or i==11:continue
 Q=G[i];v=(rings[i,0]-rings[i,4]);v-=T[i]*(v@T[i]);E1=v/np.linalg.norm(v);E2=np.cross(T[i],E1);e=np.stack([E1,E2],axis=1)
 data=[]
 for f in frames:
  c=cams[f];qxy=c(Q[None])[0,:2];pl=c(np.vstack([Q,Q+T[i],Q+E1,Q+E2]))[:,:2]; tangent=pl[1]-pl[0];n=np.array([-tangent[1],tangent[0]]);n/=np.linalg.norm(n)
  if n[1]<0:n=-n
  # Ensure projected normal positive toward lower visual sheet (downward/right of curved arc).
  rp=c(rings[i])[:,:2];oldD=(rp-qxy)@n
  railD=[]
  for kind,sign in [('upper',-1),('lower',1)]:
   z=intersections(qxy,n,np.asarray(source['boundaries'][str(f)][kind],float))
   vals=[a for a in z if a[0]*sign>=-3.0 and abs(a[0])<=65]
   if not vals:railD.append(None);continue
   d0=vals[0][0]
   if d0*sign<0:d0=0.0
   # Multiple intersections in same local width ray generally near tip; transparent record.
   railD.append({'distance_px':float(d0),'hitCandidates':z,'chosen':vals[0]})
  Arow=(pl[2:]-pl[0])@n
  data.append({'frame':f,'role':'held'if f in source['held']else'fit','guide_px':qxy.tolist(),'normal':n.tolist(),'A':Arow.tolist(),'current_rails_signed_px':[float(oldD[4]),float(oldD[0])],'upper':railD[0],'lower':railD[1]})
 # constrained 2-D transverse solve independent per silhouette support, actual source points no same material.
 fit={}
 for kind,sgn in [('upper',-1),('lower',1)]:
  rows=[p for p in data if p['role']=='fit' and p[kind] is not None]
  if len(rows)<3:fit[kind]={'status':'insufficient','n':len(rows)};continue
  M=np.array([r['A']for r in rows]);y=np.array([r[kind]['distance_px']for r in rows]);ss=np.linalg.svd(M,compute_uv=False);x=np.linalg.lstsq(M,y,rcond=None)[0]
  fit[kind]={'status':'conditional','n':len(rows),'rank':int(np.linalg.matrix_rank(M)),'condition':float(ss[0]/ss[-1])if ss[-1]>0 else None,'mean_abs_px':float(np.mean(abs(M@x-y))),'rms_px':float(np.sqrt(np.mean((M@x-y)**2))),'max_px':float(np.max(abs(M@x-y))),'world_transverse_offset_mm':(e@x*1000).tolist(),'coeff_mm':(x*1000).tolist(),'length_mm':float(np.linalg.norm(x)*1000),'signed_current_rail_mean_px':float(np.mean([r['current_rails_signed_px'][0 if kind=='upper'else 1]for r in rows])),'signed_target_mean_px':float(y.mean())}
  if arg.held:
   hh=[r for r in data if r['role']=='held'and r[kind]is not None];fit[kind]['held_actual_offset_residuals_px']=[float(np.array(r['A'])@x-r[kind]['distance_px'])for r in hh]
 aa=fit.get('upper',{}).get('coeff_mm');bb=fit.get('lower',{}).get('coeff_mm')
 angle=float(np.degrees(np.arccos(np.clip(-np.asarray(aa)@np.asarray(bb)/(np.linalg.norm(aa)*np.linalg.norm(bb)),-1,1)))) if aa is not None and bb is not None and np.linalg.norm(aa)>1e-9 and np.linalg.norm(bb)>1e-9 else None
 out.append({'station_index':i,'t':float(st),'native_width_mm':float(np.linalg.norm(rings[i,0]-rings[i,4])*1000),'guide_m':Q.tolist(),'local_tangent_world':T[i].tolist(),'basis_lower_and_optical':e.tolist(),'fit':fit,'opposed_upper_lower_vector_angle_deg':angle,'rows':data})
for o in out:
 print('station',o['station_index'],round(o['t'],3),'current physical width',round(o['native_width_mm'],2),'vector angle',round(o['opposed_upper_lower_vector_angle_deg']or 0,1))
 for k,v in o['fit'].items():print(k,{a:round(v[a],2)for a in ['condition','rms_px','max_px','length_mm','signed_current_rail_mean_px','signed_target_mean_px'] if a in v},v.get('coeff_mm'))
 for q in o['rows']:print(q['frame'],'upper',q['upper']['distance_px']if q['upper']else None,'lower',q['lower']['distance_px']if q['lower']else None,'old',np.round(q['current_rails_signed_px'],1))
# actual deterministic measurement of approximate apparent section support, never exact truth.
(D/arg.output).write_text(json.dumps({'actual_native_sha256':hashlib.sha256(A.read_bytes()).hexdigest(),'scope':'Source visible 2D paired contour ray intersections along current actual projected guide tangent normal. Each view yields a signed scalar support in local physical tangent-normal plane. Conditional 3D vector fits are approximate; hidden physical shell thickness not identified. Fit five training only; held read separately when requested.','measurements':out},indent=2))
