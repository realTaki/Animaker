"""Classify actual strict clump intersection witnesses against actual opaque
geometry depth; no claims of all-angle or motion safety."""
import os,sys,json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(Path(os.environ['ANIMAKE_REPO_ROOT'])/'base/qa'))
import strict_crossing_gate as gate
from scipy.ndimage import minimum_filter
id=sys.argv[1] if len(sys.argv)>1 else 'G11'
m=json.loads((P/f'dist/groom-{id}.json').read_text())['meshes']
head=json.loads(Path(os.environ['WILLOW_CURRENT_HEAD_MESH']).read_text())
def A(q):return np.asarray(q['P'],float),np.asarray(q['F'],int).reshape(-1,3)
def count(a,b):
 p,f=A(a);q,g=A(b);ta=p[f];tb=q[g];lo=np.maximum(ta.min((0,1)),tb.min((0,1)));hi=np.minimum(ta.max((0,1)),tb.max((0,1)))
 if (lo>hi).any():return np.empty((0,2),int)
 ia=np.where(((ta.max(1)>=lo)&(ta.min(1)<=hi)).all(1))[0];ib=np.where(((tb.max(1)>=lo)&(tb.min(1)<=hi)).all(1))[0]
 if not len(ia)or not len(ib):return np.empty((0,2),int)
 r=gate.cross_exact(p,f[ia],q,g[ib]);return np.c_[ia[r[:,0]],ib[r[:,1]]]
def inside(p,t):
 a,b,c=t;v=b-a;w=c-a;q=p-a;den=(v@v)*(w@w)-(v@w)**2
 if den<1e-24:return False
 s=((w@w)*(q@v)-(v@w)*(q@w))/den;u=((v@v)*(q@w)-(v@w)*(q@v))/den
 return s>=-1e-8 and u>=-1e-8 and s+u<=1+1e-8
def witnesses(a,b):
 out=[]
 for x,y in [(a,b),(b,a)]:
  n=np.cross(y[1]-y[0],y[2]-y[0]);n=n/max(np.linalg.norm(n),1e-18)
  s=(x-y[0])@n
  for i,j in [(0,1),(1,2),(2,0)]:
   if s[i]*s[j]>=0:continue
   q=x[i]+(x[j]-x[i])*s[i]/(s[i]-s[j])
   if inside(q,y):out.append(q)
 if not out:return []
 if len(out)>1:out.append(np.mean(out,axis=0))
 return out
records=[];pts=[];groups=[]
for i,a in enumerate(m):
 p,f=A(a)
 for j in range(i):
  b=m[j];q,g=A(b);r=count(a,b)
  for ia,ib in r:
   w=witnesses(p[f[ia]],q[g[ib]]);k=len(records);rec={'first':a['name'],'second':b['name'],'first_T':int(ia),'second_T':int(ib),'witness_count':len(w),'y_m':float(np.mean(w,axis=0)[1])if w else None,'center_m':np.mean(w,axis=0).tolist() if w else None,'visible_views':[],'visible_witnesses':{}}
   records.append(rec)
   for z in w:pts.append(z);groups.append(k)
print('actual crossing pairs',len(records),'witness points',len(pts),flush=True)
pts=np.asarray(pts);groups=np.asarray(groups)
mes=[A(q)for q in m+head]
W,H=560,700
# Exact geometric pixel-center z raster, ordinary opaque triangles; no backface
# logic so conservative for closed surfaces and actual head/pigment meshes.
def project(p,yaw,h,c):
 a=np.deg2rad(yaw);right=np.array([np.cos(a),0,-np.sin(a)]);near=np.array([np.sin(a),0,np.cos(a)]);q=p-c;sc=H/h
 return np.c_[q@right*sc+W/2,H/2-q[:,1]*sc,q@near]
def depth(yaw,h,center):
 zz=np.full((H,W),-np.inf)
 for p,f in mes:
  tr=project(p,yaw,h,center)[f];mins=np.floor(tr[:,:,:2].min(1)).astype(int);maxs=np.ceil(tr[:,:,:2].max(1)).astype(int)
  ids=np.where((maxs[:,0]>=0)&(maxs[:,1]>=0)&(mins[:,0]<W)&(mins[:,1]<H))[0]
  for k in ids:
   a,b,c=tr[k];x0=max(0,mins[k,0]);x1=min(W-1,maxs[k,0]);y0=max(0,mins[k,1]);y1=min(H-1,maxs[k,1])
   den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
   if abs(den)<1e-9:continue
   X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5);u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/den;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/den;w=1-u-v
   dd=u*a[2]+v*b[2]+w*c[2];sub=zz[y0:y1+1,x0:x1+1];ok=(u>=-1e-7)&(v>=-1e-7)&(w>=-1e-7)&(dd>sub);sub[ok]=dd[ok]
 return zz
views=[]
for yaw in [0,45,90,135,180,-135,-90,-45]:
 h=.92;c=np.array([0.,1.475,0.]);z=depth(yaw,h,c);proj=project(pts,yaw,h,c);xy=np.floor(proj[:,:2]).astype(int);valid=(xy[:,0]>=1)&(xy[:,0]<W-1)&(xy[:,1]>=1)&(xy[:,1]<H-1)
 # Small 3x3 footprint conservative near silhouette, compare closest finite surface.
 inds=np.flatnonzero(valid);vis=[]
 for i in inds:
  x,y=xy[i];q=z[y-1:y+2,x-1:x+2];q=q[np.isfinite(q)]
  if len(q)and np.min(abs(q-proj[i,2]))<=.0025:
   k=int(groups[i]);vis.append(k);records[k]['visible_witnesses'].setdefault(str(yaw),[]).append(pts[i].tolist())
 for k in set(vis):records[k]['visible_views'].append(yaw)
 views.append({'yaw':yaw,'near_surface_witness_pairs':len(set(vis))});print(yaw,views[-1],flush=True)
from collections import Counter
vis=[x for x in records if x['visible_views']];hidden=[x for x in records if x['witness_count']and not x['visible_views']]
group=lambda T:Counter((x['first'],x['second'])for x in T).most_common()
summ={'strict_pairs':len(records),'witnessed_pairs':sum(x['witness_count']>0 for x in records),'possibly_visible_in_sampled_views':len(vis),'covered_in_sampled_views':len(hidden),'unresolved_no_witness':sum(x['witness_count']==0 for x in records),'upper_y_gt_1p70_visible':sum(x['y_m']>1.7 for x in vis),'upper_y_gt_1p70_covered':sum(x['y_m']>1.7 for x in hidden),'near_surface_threshold_m':.0025,'actual_depth_camera_count':len(views),'top_possible_visible_pairs':group(vis)[:12],'notes':'Actual strict geometric witnesses, eight fixed horizontal opaque depth projections at 560x700. Potentially visible if a witness is within2.5mm of any finite true depth in local3x3 footprint. Covered in sampled views is not proof of intentional overlap or animation safety.'}
(P/f'dist/visible-current-crossing-map-{id}.json').write_text(json.dumps({'summary':summ,'views':views,'pairs':records},indent=2)+'\n');print(json.dumps(summ),flush=True)
