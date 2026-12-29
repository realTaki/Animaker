from pathlib import Path
import sys,json,hashlib,itertools
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;R=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}/base/qa');sys.path.insert(0,str(R));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
x=np.load('${ANIMAKE_HAIR_SOURCE_QUALIFICATION}/private-native-hair.npz');p=x['P'];f=x['F'];l=x['physical_label'];G=f[l==2];u=np.unique(G);src=Path('${ANIMAKE_PRIOR_HAIR_RIDGE_STUDY}/private-Akane.vrm');assert sha(src)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
pmin,pmax=p[u].min(0),p[u].max(0);center=(pmax+pmin)/2;span=float(max(pmax-pmin)*1.2);S=512;pix=span/S;y0,y1=pmin[1],pmax[1];cliptop=y0+.82*(y1-y0)
m=PosedGLB(src);parts={a.name:a for a in m.parts()};cp=[p];cf=[f[l!=2]];off=len(p)
for n,j,name,r in m.surfaces():
 if r['material']==1:continue
 pp=parts[name];cp.append(pp.points);cf.append(pp.triangles+off);off+=len(pp.points)
cp=np.vstack(cp);cf=np.vstack(cf);cameras=[Camera(center,span,y,0,size=(S,S))for y in [0,45,315]]
data=[];files=[];obsdir=D/'observed';obsdir.mkdir(exist_ok=True);qdir=D/'private';qdir.mkdir(exist_ok=True)
for ci,c in enumerate(cameras):
 h,_,de=raster(c(p),G,c.size,False);hc,_,dc=raster(c(cp),cf,c.size,False)
 safe=(h>=0)&(de>dc+1e-8);iso=h>=0;yy=(S/2-np.arange(S)[:,None]-.5)*pix+center[1];crop=yy<=cliptop
 # source actual isolate and actual full context visibility at same measured crop; no depth published to fitter.
 for tag,mm in [('iso',iso&crop),('visible',safe&crop)]:
  a=obsdir/f'train-{ci}-{tag}.png';Image.fromarray(mm.astype('u1')*255).save(a);files.append(a)
 image=clay(p,G,h,c);ctx=clay(cp,cf,hc,c);ctx[safe]=image[safe];data.append((c,h,de,dc,safe,ctx,image))
def section(y):
 T=p[G];seg=[]
 for tr in T:
  pts=[]
  for i in [0,1,2]:
   a,b=tr[i],tr[(i+1)%3]
   if (a[1]<y<b[1])or(b[1]<y<a[1]):
    q=(y-a[1])/(b[1]-a[1]);pts.append(a+q*(b-a))
  if len(pts)==2:seg.append(pts)
 if not seg:return None
 points=np.asarray(seg).reshape(-1,3);_,idx,iv=np.unique(np.round(points/1e-8).astype('i8'),axis=0,return_index=True,return_inverse=True);v=points[idx];edges=iv.reshape(-1,2);n,comp=connected_components(coo_matrix((np.ones(len(edges)),tuple(edges.T)),shape=(len(v),len(v))).tocsr(),directed=False);dg=np.bincount(edges.ravel(),minlength=len(v))
 if n!=2 or not np.all(dg==2):return None
 pol=sorted([v[comp==i]for i in range(n)],key=lambda q:float(q[:,0].mean()))
 if min(np.ptp(q[:,0])for q in pol)<.001:return None
 return pol
def choose(q,axis,sgn):
 # fixed extremal coordinate, then nearer z, then x
 k=np.lexsort((q[:,0],-q[:,2],-sgn*q[:,axis]))[0];return q[k]
def select_visible(c,h,de,dc,safe,point):
 pr=c(point[None,:])[0];ix=int(np.floor(pr[0]));iy=int(np.floor(pr[1]));out=[]
 for a,b in itertools.product(range(max(0,ix-2),min(S,ix+3)),range(max(0,iy-2),min(S,iy+3))):
  if not safe[b,a]:continue
  r=np.hypot(a+.5-pr[0],b+.5-pr[1])
  if r<=np.sqrt(2) and abs(de[b,a]-pr[2])<=2*pix:
   out.append((r,abs(de[b,a]-pr[2]),a,b))
 if not out:return None
 r,d,a,b=min(out);return [a+.5,b+.5]
rows=[];truth=[];allmark=[]
for row,t in enumerate(np.linspace(.02,.8,25)):
 y=y0+t*(y1-y0);q=section(y);marks=[];rr={'row':row,'fraction':float(t),'section_qualified_for_annotation':q is not None,'source_visible_markers':{}}
 if q is not None:
  for j,poly in enumerate(q):
   sign=-1 if j==0 else 1;side='L'if j==0 else'R'
   for name,point in [('outer',choose(poly,0,sign)),('inner',choose(poly,0,-sign)),('crest',choose(poly,2,1))]:
    o={}
    for ci,(cam,h,de,dc,safe,_,_) in enumerate(data):
     v=select_visible(cam,h,de,dc,safe,point)
     if v is not None:o[str(ci)]=v
    # common known camera projection matrix, rank and actual observation triangulation residual only (no true P is fit input)
    qv=np.vstack([cameras[int(i)].axes[:2]for i in o])if o else np.empty((0,3));rhs=np.asarray([[v[0]-S/2,S/2-v[1]]for v in o.values()]).ravel()*pix
    if len(o)>=2:
     rank=int(np.linalg.matrix_rank(qv));cond=float(np.linalg.cond(qv));hit=np.linalg.lstsq(qv,rhs,rcond=None)[0];rms=float(np.sqrt(np.mean(((qv@hit-rhs)/pix)**2)));angle=max(min(abs(cameras[int(a)].yaw-cameras[int(b)].yaw),360-abs(cameras[int(a)].yaw-cameras[int(b)].yaw))for a,b in itertools.combinations(o,2));ok=rank==3 and cond<=4 and angle>=30 and rms<=2
    else:rank=int(np.linalg.matrix_rank(qv))if len(qv)else 0;cond=None;rms=None;angle=None;ok=False
    k=f'{side}-{name}';rr['source_visible_markers'][k]={'views':o,'qualified':bool(ok),'rank':rank,'condition':cond,'angular_baseline_deg':angle,'pixel_RMS':rms};truth.append({'row':row,'name':k,'actual_point_m':point.tolist()});allmark.append((row,k,o,ok))
 rows.append(rr)
paired=sum(all(r['source_visible_markers'].get(k,{}).get('qualified',False)for k in ['L-crest','R-crest'])for r in rows);extent=sum(all(r['source_visible_markers'].get(k,{}).get('qualified',False)for k in ['L-inner','R-inner','L-outer','R-outer'])for r in rows)
summary={'paired_crests_rows':paired,'all4_extents_rows':extent,'N':len(rows),'row_section_qualified':sum(r['section_qualified_for_annotation']for r in rows),'gates':{'paired_crests':paired/len(rows)>=.70,'all4_extents':extent/len(rows)>=.60},'marker_counts':{k:sum(r['source_visible_markers'].get(k,{}).get('qualified',False)for r in rows)for k in ['L-crest','R-crest','L-inner','R-inner','L-outer','R-outer']}}
receipt={'source_sha256':sha(src),'source_scope':'Actual source-capture semantic point oracle (physical x extrema and z crown on native closed section loops, only actual visible pixels); no source P, native target depth, or source topology in observation table.','camera':[c.describe()for c in cameras],'crop':{'upper_fraction':.82},'source_observed_rows':rows,'qualification':summary}
a=obsdir/'actual-visible-semantic-table.json';a.write_text(json.dumps(receipt,indent=2));files.append(a);(qdir/'truth-source-marker-receipt.json').write_text(json.dumps(truth,indent=2))
board=Image.new('RGB',(3*512,580),(246,243,238));g=ImageDraw.Draw(board);font=lambda z:ImageFont.load_default(size=z);g.text((10,5),'Actual native Akane back double-lobe | observed marker qualification, only true source pixels',fill='#243748',font=font(24));g.text((10,38),'Crest cyan / outer yellow / inner red | dot = actual pixel; hidden = no point',fill='#243748',font=font(16))
for ci,(c,h,de,dc,safe,ctx,image)in enumerate(data):
 im=Image.fromarray(ctx.copy());dr=ImageDraw.Draw(im)
 for row,k,o,ok in allmark:
  v=o.get(str(ci))
  if v is None:continue
  X,Y=v;color='#51e5eb'if k.endswith('crest')else ('#f6de55'if k.endswith('outer')else '#ff5b6d');dr.ellipse((X-3,Y-3,X+3,Y+3),fill=color,outline='#1d2930',width=1)
 board.paste(im,(ci*512,65))
board.save(qdir/'actual-marker-source-board.jpg',quality=92);print(json.dumps(summary,indent=2))
