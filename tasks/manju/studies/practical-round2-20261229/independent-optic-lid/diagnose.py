"""No fitting; locate actual native failed face and context identities."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
from base.qa.render_views import Camera
from geom import cross
A=PosedGLB(D/'candidate.glb');P={p.name:p for p in A.parts()};Q={p.name:p for p in A.parts(morphs={'Blink':1})};m=json.loads((D/'private-native-rings.json').read_text());c=json.loads((D/'private-chart.json').read_text());res=json.loads((D/'geometry-receipt.json').read_text())
p=P['head/0'];q=Q['head/0'];F=p.triangles;H,hiv=np.unique(p.points,axis=0,return_inverse=True);G=hiv[F];E=np.unique(np.sort(np.vstack((G[:,[0,1]],G[:,[1,2]],G[:,[2,0]])),axis=1),axis=0);dd=np.linalg.norm(H[E[:,1]]-H[E[:,0]],axis=1)*1000
graph=coo_matrix((np.r_[dd,dd],(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(len(H),len(H))).tocsr()
dist={s:dijkstra(graph,directed=False,indices=hiv[m[s]['skin_raw_ids']],min_only=True)[hiv]for s in ('R','L')}
def normal(x):
 t=x[F];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);ar=np.linalg.norm(n,axis=1);return n/ar[:,None],ar
n0,a0=normal(p.points);n1,a1=normal(q.points);dot=np.sum(n0*n1,axis=1)
bad=set(np.flatnonzero(dot<=0).tolist())
selfpairs=res['actual_native_morph_rows'][-1]['head_mouth_shell']['strict_face_pairs_first20'];bad|={i for pair in selfpairs for i in pair if i<len(F)}
ctx=[P[n]for n in P if n not in ('head/0','mouth/0','eye.R/0','eye.L/0')];offset=np.r_[0,np.cumsum([len(x.triangles)for x in ctx])]
owners=[]
for r in res['actual_native_morph_rows']:
 for f,g in r['new_ctx_first20']:
  k=int(np.searchsorted(offset,g,side='right')-1)
  owners.append({'weight':r['weight'],'head_face_id':f,'context_owner':ctx[k].name,'context_local_face_id':int(g-offset[k])})
  if r['weight']==1:bad.add(f)
rows=[]
for f in sorted(bad):
 ids=F[f];s=min(('R','L'),key=lambda side:dist[side][ids].min());axes=np.asarray(c[s]['axes']);C=np.asarray(c[s]['center']);a=(p.points[ids]-C)@axes.T*1000;b=(q.points[ids]-C)@axes.T*1000
 ar0=float(cross(a[1,:2]-a[0,:2],a[2,:2]-a[0,:2]));ar1=float(cross(b[1,:2]-b[0,:2],b[2,:2]-b[0,:2]));rawrim=set(m[s]['skin_raw_ids']);rr=np.asarray(m[s]['skin_raw_ids']);u=(p.points[rr]-C)@axes.T*1000;ci=c[s]['canthi_ring_indices'];cdis=np.min(np.linalg.norm(a[:,None,:2]-u[ci][None,:,:2],axis=2))
 rows.append({'native_head_face_id':f,'nearest_eyelid_region':s,'dot_actual_neutral_to_strong':float(dot[f]),'actual_face_area_ratio':float(a1[f]/a0[f]),'chart_signed_double_area_neutral_mm2':ar0,'chart_signed_double_area_strong_mm2':ar1,'chart_projection_sign_flip':bool(ar0*ar1<0),'actual_vertex_geodesic_to_original_rim_mm_minmax':[float(dist[s][ids].min()),float(dist[s][ids].max())],'actual_face_vertices_on_true_rim':sum(int(i in rawrim)for i in ids),'nearest_original_canthus_chart_distance_mm':float(cdis),'actual_max_vertex_move_mm':float(np.linalg.norm(q.points[ids]-p.points[ids],axis=1).max()*1000)})
out={'candidate_sha256':res['candidate_sha256'],'actual_strong_nonpositive_head_faces':np.flatnonzero(dot<=0).tolist(),'actual_strong_skin_self_pair':selfpairs,'actual_native_failed_face_rows':rows,'actual_new_context_owners':owners,'scope':'Descriptive actual readback only. The same candidate has no eye/skin penetration; local skin triangles flip and cross, and hair/other native context contacts newly arise. No retune.'}
(D/'failure-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
# Native stock clay and exact diagnostic actual physical wire for worst single self pair.
I=np.asarray(Image.open(D/'stock.png').convert('RGB'));acq=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'));W,Hh=320,380
fs=[0,45,70,90];selected=set(out['actual_strong_nonpositive_head_faces']);selected|={ix for pair in selfpairs for ix in pair}
B=Image.new('RGB',(1400,470),(249,249,247));dr=ImageDraw.Draw(B)
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',n)
dr.text((18,12),'Actual skin deformation failure · native face wires at identical camera coordinates',font=font(28,True),fill='#283c40')
dr.text((18,51),'Orange/red wires are true flipped faces and the strict self pair, drawn even if hidden. Static optic clearance independently passed.',font=font(17),fill='#435159')
for j,f in enumerate(fs):
 cam=Camera([0,1.45,0],.38,float(acq['yaw'][f]),0,(Hh,W));xx=18+j*344
 for k,(shape,row)in enumerate(((p,6),(q,8))):
  # Uniform exact crop at native pixels; diagnostic lines intentionally overlay.
  im=Image.fromarray(I[row*Hh:(row+1)*Hh,j*W:(j+1)*W]).crop((0,130,W,275))
  draw=ImageDraw.Draw(im);project=cam(shape.points)
  for i in sorted(selected):
   xy=project[F[i],:2];xy[:,1]-=130
   points=[tuple(v)for v in xy];draw.line(points+[points[0]],fill='#d93b21'if i in out['actual_strong_nonpositive_head_faces']else '#f2a327',width=2)
  yy=82+k*175;B.paste(im,(xx,yy+26));dr.text((xx,yy),f'f{f} · '+('neutral'if k==0 else 'strong'),font=font(17,True),fill='#334950')
dr.text((18,435),'Actual strong skin self pair 10392/10395, nonpositive facets 4. Head/optical cross0; full strong not accepted.',font=font(19,True),fill='#8b382a')
B.save(D/'actual-failure-wire.jpg',quality=93)
