from pathlib import Path
import sys,json,time,hashlib,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
repo,wd,bfile=map(Path,sys.argv[1:]);sys.path.insert(0,str(repo/'base/qa'))
from posed_glb import PosedGLB
from strict_crossing_gate import exact,cross_exact
from render_views import Camera
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
T0=time.monotonic()
for mf in ('prereg.sha256','freeze.sha256'):
 for l in (wd/mf).read_text().splitlines():
  h,n=l.split('  ',1);assert sha(wd/n)==h,n
build=json.loads((wd/'build.json').read_text());b=PosedGLB(bfile);a=PosedGLB(wd/'candidate.glb')
assert sha(bfile)==build['B_sha256']and sha(wd/'candidate.glb')==build['A_sha256']
assert b.file.bin==a.file.bin[:len(b.file.bin)]
for k in ('nodes','skins','animations','scenes','materials','images','textures','samplers'):
 assert b.doc.get(k)==a.doc.get(k)
for k in ('accessors','bufferViews'):assert b.doc[k]==a.doc[k][:len(b.doc[k])]
A={n:p for _,_,n,p in a.surfaces()};B={n:p for _,_,n,p in b.surfaces()};assert set(A)==set(B)
changed={r['sleeve']for r in build['rows']};selected=changed|{r['cuff']for r in build['rows']}
assert all(A[n]==B[n]for n in A.keys()-changed)
for q in build['rows']:
 n=q['sleeve'];pa,pb=A[n],B[n];assert all(pa[k]==pb[k]for k in pa if k!='attributes')
 aa={k:a.array(v)for k,v in pa['attributes'].items()};bb={k:b.array(v)for k,v in pb['attributes'].items()}
 assert all(np.array_equal(aa[k],bb[k])for k in aa if k!='WEIGHTS_0')
 assert np.array_equal(aa['WEIGHTS_0'][:140],bb['WEIGHTS_0'][:140])
 assert int(np.any(aa['WEIGHTS_0']!=bb['WEIGHTS_0'],axis=1).sum())==q['changedRows']
 assert np.array_equal(a.triangles(n,pa),b.triangles(n,pb))
assert sum(q['changedRows']for q in build['rows'])==36
def posed(m,clip,t):return {p.name:p for p in(m.parts(clip=clip,time=t)if clip else m.parts())}
def topo(p):
 P,F=p.points,p.triangles;v,iv=np.unique(P,axis=0,return_inverse=True);f=iv[F];Q=v[f]
 nn=np.cross(Q[:,1]-Q[:,0],Q[:,2]-Q[:,0]);ll=np.linalg.norm(nn,axis=1);mx=np.linalg.norm(Q-np.roll(Q,1,axis=1),axis=2).max(1)
 zero=ll<=1e-7*np.maximum(mx,1e-30)**2;U=nn/np.maximum(ll,1e-30)[:,None];edges=collections.defaultdict(list)
 for k,(x,y,z)in enumerate(f):
  for i,j in ((x,y),(y,z),(z,x)):edges[tuple(sorted((int(i),int(j))))].append((i<j,k))
 pairs=[p for p in edges.values()if len(p)==2]
 return {'V':len(v),'T':len(f),'zero':int(zero.sum()),'boundary':sum(len(p)==1 for p in edges.values()),'over':sum(len(p)>2 for p in edges.values()),'wrong':int(sum(p[0][0]==p[1][0]for p in pairs)),'fold170':int(sum(U[p[0][1]]@U[p[1][1]]<np.cos(np.deg2rad(170)) for p in pairs)),'self':int(len(exact(v,f,np.ones(len(f),bool))))}
def contacts(parts):
 pair={}
 for n in selected:
  p=parts[n]
  for k,q in parts.items():
   if n==k or k in selected and k<n:continue
   if not ((p.points.max(0)>=q.points.min(0))&(q.points.max(0)>=p.points.min(0))).all():continue
   h=cross_exact(p.points,p.triangles,q.points,q.triangles)
   if len(h):pair[' | '.join(sorted((n,k)))]=int(len(h))
 return pair
def seam_normal_angles(s,c,ia,ib):
 def normal(p,i,j):
  F=p.triangles;ids=np.flatnonzero((F==i).any(1)&(F==j).any(1));assert len(ids)==1
  q=p.points[F[ids[0]]];n=np.cross(q[1]-q[0],q[2]-q[0]);return n/np.linalg.norm(n)
 out=[]
 for j in range(len(ia)):
  k=(j+1)%len(ia);u=normal(s,ia[j],ia[k]);v=normal(c,ib[j],ib[k]);out.append(np.degrees(np.arccos(np.clip(u@v,-1,1))))
 return np.asarray(out)
def stat(x):
 a=np.asarray(x,float);return {'mean':float(a.mean()),'p50':float(np.median(a)),'p95':float(np.quantile(a,.95)),'max':float(a.max())}
poses=json.load(open(wd/'poses.json'));results=[];rest_ok=True;b_ok=True;controls=True;art=False;physical=True;ctx_ok=True;waveA=[]
OWN={tuple(sorted((x['sleeve'],x['cuff'])))for x in build['rows']}
for clip,t in poses['poses']:
 pA,pB=posed(a,clip,t),posed(b,clip,t)
 assert sum(len(p.triangles)for p in pA.values())==sum(len(p.triangles)for p in pB.values())==51630
 assert all(np.array_equal(pA[n].points,pB[n].points)and np.array_equal(pA[n].triangles,pB[n].triangles)for n in A.keys()-changed)
 row={'pose':clip,'time':t,'arms':{},'seams':[]}
 for q in build['rows']:
  n,c=q['sleeve'],q['cuff'];ia=np.array(q['sleeveRows']);ib=np.array(q['cuffRows'])
  assert np.array_equal(pA[n].points[:140],pB[n].points[:140])
  r={'side':q['side']}
  for arm,p in [('A',pA),('B',pB)]:
   d=np.linalg.norm(p[n].points[ia]-p[c].points[ib],axis=1)*1000
   z=seam_normal_angles(p[n],p[c],ia,ib)
   r[arm]={'gapMm':stat(d),'gapPerPairedVertexMm':d.tolist(),'physicalCrossInterfaceDihedralDeg':stat(z)}
   if arm=='B':b_ok&=d.max()<=.001
   if clip is None:rest_ok&=d.max()<=.001
   if arm=='A':
    if clip=='Gentle wave and return'and q['side']=='L':waveA.append(float(d.max()))
    else:controls&=d.max()<=.001
  row['seams'].append(r)
 for arm,p in [('A',pA),('B',pB)]:
  tops={n:topo(p[n])for n in sorted(selected)}
  physical &= all(all(x[k]==0 for k in ('zero','over','wrong','fold170','self'))for x in tops.values())
  cross=contacts(p);row['arms'][arm]={'selectedPhysical':tops,'strictNamedContextPairs':cross,'strictCrossTotal':sum(cross.values())}
 ca,cb=row['arms']['A']['strictNamedContextPairs'],row['arms']['B']['strictNamedContextPairs']
 inc={n:[ca.get(n,0),v]for n,v in cb.items()if v>ca.get(n,0)and tuple(n.split(' | '))not in OWN}
 ctx_ok&=not inc;row['BIncreasedNonOwnContextPairs']=inc
 results.append(row)
 print(clip,t,[(x['side'],x['A']['gapMm']['max'],x['B']['gapMm']['max'])for x in row['seams']],row['arms']['A']['strictCrossTotal'],row['arms']['B']['strictCrossTotal'],inc,flush=True)
# Fixed actual stock camera planned before scoring; report projected gap for same rows.
stock=[]
for yaw,side,clip,t in poses['stock']:
 ppA,ppB=posed(a,clip,t),posed(b,clip,t)
 q=next(r for r in build['rows']if r['side']==side);n,c=q['sleeve'],q['cuff'];ia=np.array(q['sleeveRows']);ib=np.array(q['cuffRows'])
 target=ppB[c].points[ib].mean(0);cam=Camera(target,poses['stock_span_m'],yaw,size=(370,330))
 errors={}
 for arm,p in [('A',ppA),('B',ppB)]:
  e=np.linalg.norm(cam(p[n].points[ia])[:,:2]-cam(p[c].points[ib])[:,:2],axis=1);errors[arm]=stat(e)
 stock.append({'yaw':yaw,'side':side,'clip':clip,'time':t,'target':target.tolist(),'span':poses['stock_span_m'],'actualGapPx':errors})
(wd/'stock-config.json').write_text(json.dumps({'views':stock},indent=2)+'\n')
maxproj=max(r['actualGapPx']['A']['max']for r in stock)
gates={'exact_same_native_geometry_and_only36_weight_rows_rest_seam':bool(rest_ok),'shared_B_pose_seam_le_.001mm':bool(b_ok),'actual_A_wave_L_nonzero_ge_.01mm_controls_le_.001mm':bool(max(waveA)>=.01 and controls),'physical_selected_zero_defects':bool(physical),'B_no_increase_non_own_context':bool(ctx_ok)}
# Compact actual numeric visual: magnitudes and physical seam only, no fabricated shape.
W,H=1040,500;im=Image.new('RGB',(W,H),'#f4f0eb');d=ImageDraw.Draw(im)
def font(n):return ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',n)
title=font(24);txt=font(16);small=font(14)
d.text((12,9),'Manju | fixed physical wrist seam, native weights only',font=title,fill='#23384a')
d.text((12,43),'A = independent original sleeve angular weights; B = exact shared cuff weights. Same native geometry and clips.',font=txt,fill='#304d63')
mx=max(x['A']['gapMm']['max']for r in results for x in r['seams']);y0=100;plot=560
for i,r in enumerate(results):
 y=y0+i*37;label=f"{(r['pose']or 'Rest').replace(' and return','')} {r['time']}"
 d.text((12,y),label,font=small,fill='#23384a')
 for s,clr,dy in [('L','#cf8a55',0),('R','#7996af',12)]:
  z=next(q for q in r['seams']if q['side']==s);v=z['A']['gapMm']['max'];bv=z['B']['gapMm']['max']
  d.rectangle((192,y+dy,192+max(0,v/max(mx,1e-12)*plot),y+dy+8),fill=clr)
  d.text((770,y+dy-2),f'{s}: A {v:.4f}mm | B {bv:.4f}mm',font=small,fill='#23384a')
d.text((12,446),f'Actual max A gap {mx:.4f} mm; max fixed closeup projection {maxproj:.3f}px. Scoped gates {sum(gates.values())}/{len(gates)}. No full role/hair dynamics claim.',font=small,fill='#304d63')
im.save(wd/'actual-gap-chart.jpg',quality=93,subsampling=0)
summary={'scope':'Matched original actual native Manju cuff/sleeve weights only. Actual clips/fractions, source geometry not changed. Prior geometric closure evidence preserved. No true dynamic hair fixture, source art or continuous motion inference.','A_sha256':sha(wd/'candidate.glb'),'B_sha256':sha(bfile),'samePhysicalTriangles':51630,'actualPoseRows':results,'maxAWaveLeftGapMm':max(waveA),'allNegativeControlGapsLe001Mm':bool(controls),'maxFixedStockGapPx':maxproj,'practicalHalfPixelVisibleCue':bool(maxproj>=.5),'stockCameras':stock,'gates':gates,'numericCount':sum(gates.values()),'elapsedSeconds':time.monotonic()-T0,'chartSHA':sha(wd/'actual-gap-chart.jpg')}
(wd/'result.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(json.dumps({k:summary[k]for k in ('gates','maxAWaveLeftGapMm','maxFixedStockGapPx','numericCount','elapsedSeconds')},indent=2),flush=True)
