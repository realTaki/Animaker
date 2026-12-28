"""Actual standard GLB P/I/N, same analytic depth-tested ordinary clay as prior C1 audit.
No candidate changes or fit; measured-camera and historical diagnostics stay separate."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,collections
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes,binary_dilation
D=Path(__file__).resolve().parent;R=Path('/workspace/animake-manju-broad-carrier62')
O=Path('/tmp/animake-pr14-13-review62.RApK3v')
os.chdir(R);spec=importlib.util.spec_from_file_location('prior_renderer',R/'render-actual.py');ra=importlib.util.module_from_spec(spec);spec.loader.exec_module(ra);os.chdir(D)
sys.path[:0]=[str(D/'pinned/base/qa'),str(D/'pinned/base/fit')]
from mesh_report import mesh_report
from head_neck import closed_surface
from strict_crossing_gate import exact
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
fit=json.loads((D/'fit-result.json').read_text());pre=json.loads((D/'preflight.json').read_text())
a=np.load(D/'acquisition.npz');ctrl=np.load(D/'editable-controls.npz')
assert sha(D/'marker-head-joined.glb')==fit['modelSHA256'];assert sha(D/'acquisition.npz')==pre['acquisition_sha256']
paths={'C1':R/'local-semantic-followup/C1-cc1.glb','joined-old':O/'actual-manju-joined.glb','marker-new':D/'marker-head-joined.glb'}
strict_expected={'C1':'e3c8ae7f95babb8a7f80c65f81a76404fee3852cbd52410f57af17da8fd188ad','joined-old':'6459309ef01937d44e12a3c8cd2c19fa27ff412e4f101b71ebb11a9be6fedd6a','marker-new':fit['modelSHA256']}
raw={k:ra.pbr_binary(path)[:3]for k,path in paths.items()}
assert all(sha(paths[k])==v for k,v in strict_expected.items())
# Exact raw official GLB independent physical report on new, before historical normalization
P,F,N=raw['marker-new'];phys=mesh_report(P,F)
assert all(np.isfinite(x).all() for x in (P,N));assert np.all(F>=0) and F.max()<len(P)
# Report actual normal direction/support without using render normal for dihedral.
w,idx=np.unique(P,axis=0,return_inverse=True);f=idx.reshape(-1)[F]
g=w[f];nn=np.cross(g[:,1]-g[:,0],g[:,2]-g[:,0]);areas=np.linalg.norm(nn,axis=1)
E=collections.defaultdict(list)
for i,t in enumerate(f):
 for k,j in zip(t,np.roll(t,-1)):E[tuple(sorted((int(k),int(j))))].append((i,int(k),int(j)))
norm=nn/areas[:,None];edge=np.array([e for e,v in E.items() if len(v)==2]);adj=np.array([[v[0][0],v[1][0]]for v in E.values() if len(v)==2])
Dg=np.degrees(np.arccos(np.clip(np.sum(norm[adj[:,0]]*norm[adj[:,1]],axis=1),-1,1)))
loc=w[edge].mean(1);vol=np.sum(np.einsum('ij,ij->i',g[:,0],np.cross(g[:,1],g[:,2])))/6
# Use exact earlier spatial region coordinate mapping. Positive Y up/crown1 and same 520/528 ratio.
hist={}
for k,(p,f,n) in raw.items():
 if k!='C1':
  p=p*(520/528);p[:,1]+=1-p[:,1].max()
 hist[k]=(p,f,n)
def angular(p,f):
 w,iv=np.unique(p,axis=0,return_inverse=True);f=iv.reshape(-1)[f];g=w[f];n=np.cross(g[:,1]-g[:,0],g[:,2]-g[:,0]);n=n/np.linalg.norm(n,axis=1)[:,None];edge=collections.defaultdict(list)
 for i,t in enumerate(f):
  for a,b in zip(t,np.roll(t,-1)):edge[tuple(sorted((int(a),int(b))))].append(i)
 z=[];wit=[]
 for ab,rs in edge.items():
  if len(rs)!=2:continue
  x,y,zv=w[list(ab)].mean(0)
  if -.03<y<.13 and zv>.04:
   h=float(np.degrees(np.arccos(np.clip(n[rs[0]]@n[rs[1]],-1,1))));z.append(h)
   if h>40:wit.append({'edge':list(ab),'positionH':[float(x),float(y),float(zv)],'angle':h})
 return {'edges':len(z),'p95Degrees':float(np.percentile(z,95)),'maxDegrees':float(max(z)),'above40':len(wit),'witnesses':wit}
throat={k:angular(p,f)for k,(p,f,n)in hist.items()}
physical={'rawVertices':len(P),'weldedVertices':len(w),'triangles':len(f),'edges':len(E),'Euler':len(w)-len(E)+len(f),'signedVolumeH3':float(vol),'minTriangleAreaH2':float(min(areas)/2),'allFacetAnglesP95':float(np.percentile(Dg,95)),'storedNormalLengthRange':[float(np.linalg.norm(N,axis=1).min()),float(np.linalg.norm(N,axis=1).max())],'mesh_report_raw':phys,'commonAnteriorChinThroatAngles':throat}
(D/'actual-physical.json').write_text(json.dumps(physical,indent=2)+'\n')
print('actual raw physical',phys,'throat', {k:{j:v for j,v in w.items() if j!='witnesses'}for k,w in throat.items()},flush=True)
# Camera systems:
# marker candidate raw unit H=520, unaligned to any held frame. Export removed centre_z;
# only global fixed registration restores that component. Comparators converted once.
marker={}
for k,(p,f,n)in raw.items():
 if k=='C1':
  p=p*(528/520);p[:,1]-=528/520  # C1 world crown y=1 normalized528
 elif k=='joined-old':
  p=p.copy();p[:,1]-=p[:,1].max() # original historical crown alignment
 marker[k]=(p,f,n)
# use same prior analytic actual GLB raster with its fixed 264/H convention,
# transforming globally once into its coordinate scale for marker canvas
marker={k:(p*(260/264),f,n)for k,(p,f,n)in marker.items()}
cfg=pre['global_alignment'];top=pre['crown_common_raw_crop_y'];H=pre['height_px']
def camera(f,yaw):
 x=(cfg['axis']+cfg['rigid_x_offset_px']*np.cos(np.radians(yaw))-cfg['surface_center_z_px']*np.sin(np.radians(yaw)))/2
 return {'yaw':float(yaw),'centerX':float(x),'centerY':(top/2-180)/264}
def edge(m):return ra.edge(m)
def marker_valid(f,yaw,cam):
 y,x=np.mgrid[:400,:310];hh=(y-top/2)/260
 common=(hh>=3/520)&(hh<(520-2)/520)
 v=common.copy()
 ear=(hh>=.55)&(hh<=.84);t=abs((yaw+180)%360-180)
 if t<28 or t>152:v&=~ear
 elif t<66 or t>120:v&=~(ear&((x>cam['centerX']) if yaw%360<180 else (x<cam['centerX'])))
 return common,v
def draw_wire(p,edges,depth,cam,tol=.004):
 xy,z,_=ra.project(p,cam);mask=np.zeros(depth.shape,bool);height,width=depth.shape
 for i,j in edges:
  d=xy[j]-xy[i];n=max(2,int(np.linalg.norm(d)*3)+1);s=np.linspace(0,1,n)
  u=xy[i]+s[:,None]*d;zz=z[i]+s*(z[j]-z[i]);x=np.floor(u[:,0]).astype(int);y=np.floor(u[:,1]).astype(int)
  valid=(x>=0)&(x<width)&(y>=0)&(y<height);x=x[valid];y=y[valid];zz=zz[valid]
  # Actual final surface depth tested; no hidden/back cage edges.
  vis=np.isfinite(depth[y,x])&(zz>=depth[y,x]-tol)
  mask[y[vis],x[vis]]=True
 return mask
# Actual evaluated 72×72 writer lattice (not triangle diagonals), every 3rd row/meridian shown legibly.
np_raw=raw['marker-new'][0];k=np.arange(len(np_raw)).reshape(73,73)
wire_edges=[]
for row in range(3,72,3):
 for j in range(72):wire_edges.append((k[row,j],k[row,j+1]))
for j in range(0,72,3):
 for i in range(72):wire_edges.append((k[i,j],k[i+1,j]))
wire_edges=np.array(wire_edges)
# Reconstruct genuine editable radial-control positions; underlying head before neck
# attachment, not an actual attached low quad mesh. Occlusion-tested against final binary.
s=closed_surface(int(H),float(cfg['surface_center_z_px']))
assert np.array_equal(s.up,ctrl['up']) and np.array_equal(s.round,ctrl['turn'])
Q=s.points(ctrl['r'])[0];Q=(Q-[0,0,s.centre[2]])*[1,-1,1]/H*(260/264)
kk=np.arange(len(Q)).reshape(len(s.up),s.width)
control_edges=[]
for row in range(0,len(s.up),3):
 for j in range(s.width):control_edges.append((kk[row,j],kk[row,(j+1)%s.width]))
for j in range(0,s.width,3):
 for row in range(len(s.up)-1):control_edges.append((kk[row,j],kk[row+1,j]))
control_edges=np.array(control_edges)
# Real original reference masks, no recalibration or post-fit alignment.
rows=[];tiles={};positions={int(f):i for i,f in enumerate(a['frames'])}
ra.W,ra.H=310,400
collect=sorted(set(pre['frame_split']['train'])|set(pre['frame_split']['shape_only_held'])|set(pre['frame_split']['historic_diag']))
board_frames=[0,45,86,115,138,176,210]
for f0 in collect:
 i=positions[f0];rgb=Image.fromarray(a['rgb'][i]).resize((310,400),Image.Resampling.LANCZOS);src=np.asarray(Image.fromarray(a['mask'][i]).resize((310,400),Image.Resampling.NEAREST))>0
 trusted=bool(a['trust'][f0]);yaw=float(a['yaw'][f0]) if trusted else float(ra.C['frames'][str(f0)]['yaw'])
 cam=camera(f0,yaw);common,earfree=marker_valid(f0,yaw,cam)
 rec={'frame':f0,'yaw':yaw,'cameraQualified':trusted,'split':'train' if f0 in pre['frame_split']['train'] else 'shape-only-held' if f0 in pre['frame_split']['shape_only_held'] else 'historical diagnostic','raw_source_mask_sha256':hashlib.sha256(a['mask'][i].tobytes()).hexdigest(),'centerX':cam['centerX'],'centerY':cam['centerY'],'arms':{}}
 outs={}
 for key,(p,f,n) in marker.items():
  cl,mask,depth,_=ra.raster(p,f,n,cam);mask=binary_fill_holes(mask)
  rec['arms'][key]={'ear_omitted':ra.metrics(src,mask,earfree),'all_observable_down_to_chin':ra.metrics(src,mask,common)}
  if f0 in board_frames:outs[key]=(cl,mask,depth)
 if f0 in board_frames:
  clay,m,depth=outs['marker-new'];wire=draw_wire(marker['marker-new'][0],wire_edges,depth,cam)
  wc=draw_wire(Q,control_edges,depth,cam,.006)
  source=np.asarray(rgb)
  over=(source*.7+255*.3).astype(np.uint8);over[wire]=[20,146,215]
  ct=(source*.7+255*.3).astype(np.uint8);ct[wc]=[30,158,80]
  comp=(source*.50+255*.50).astype(np.uint8);comp[binary_dilation(edge(src)&earfree)]=[220,35,40];comp[edge(outs['joined-old'][1])&earfree]=[228,155,0];comp[edge(m)&earfree]=[0,170,215]
  tiles[f0]=[rgb,Image.fromarray(outs['C1'][0]),Image.fromarray(outs['joined-old'][0]),Image.fromarray(over),Image.fromarray(ct),Image.fromarray(clay),Image.fromarray(comp)]
  rec['actualVisibleEvaluatedWirePixels']=int(wire.sum());rec['actualVisibleControlEdgesPixels']=int(wc.sum())
 rows.append(rec);print('mark',f0,trusted,rec['split'],[round(rec['arms'][k]['ear_omitted']['symmetricContourPx'],3)for k in marker],flush=True)
 # Actual source/arm masks retained compactly for each measured-camera sample;
 # render mask data derived once from same actual raw standard meshes. Store arrays below.
 # No raw source duplication outside original acquisition; actual per-arm masks
 # captured anew only for this checkpoint.
# Legacy exactly same source/mask/camera and valid ROI (separate historical evidence)
ra.W,ra.H=310,360
legacy=[];legtiles={}
for f0 in pre['frame_split']['historic_diag']:
 cam=ra.C['frames'][str(f0)];ip,mp=ra.o.paths(f0);src=Image.open(ip).convert('RGB');mask=np.asarray(Image.open(mp).convert('L'))>127;valid,_=ra.allowed(f0)
 rec={'frame':f0,'yaw':float(cam['yaw']),'arms':{},'sourceRGBSHA':sha(ip),'sourceMaskSHA':sha(mp)}
 outs={}
 for key,(p,f,n) in hist.items():
  cl,m,_,_=ra.raster(p,f,n,cam);m=binary_fill_holes(m);rec['arms'][key]=ra.metrics(mask,m,valid);outs[key]=(cl,m)
 comp=(np.asarray(src)*.5+255*.5).astype(np.uint8)
 comp[binary_dilation(edge(mask)&valid)]=[220,35,40];comp[edge(outs['joined-old'][1])&valid]=[228,155,0];comp[edge(outs['marker-new'][1])&valid]=[0,170,215]
 legtiles[f0]=[src,*[Image.fromarray(outs[k][0])for k in hist],Image.fromarray(comp)]
 legacy.append(rec);print('legacy',f0,[round(rec['arms'][k]['symmetricContourPx'],3)for k in hist],flush=True)
font=lambda s:ImageFont.load_default(size=s)
def board(file,frames,ts,labels,records,title,footer,marker_board):
 W=260;Hh=335 if marker_board else 302;g=26
 width=W*len(frames);height=63+len(labels)*(Hh+g)+42
 im=Image.new('RGB',(width,height),'#f8f6f0');draw=ImageDraw.Draw(im);draw.text((8,7),title,font=font(27),fill='#12263e')
 for j,f0 in enumerate(frames):
  rec=next(x for x in records if x['frame']==f0)
  lab=f'f{f0:03} | {rec["yaw"]:+.1f}°' + (' prior!' if marker_board and not rec['cameraQualified'] else '')
  draw.text((j*W+8,40),lab,font=font(17), fill='#12263e')
 for i,lab in enumerate(labels):
  y=64+i*(Hh+g);draw.text((8,y+3),lab,font=font(18),fill='#12263e')
  for j,f0 in enumerate(frames):im.paste(ts[f0][i].resize((W,Hh),Image.Resampling.LANCZOS),(j*W,y+g))
 draw.text((8,height-30),footer,font=font(15),fill='#12263e')
 im.save(D/file,quality=89,subsampling=0)
board('actual-marker-board.jpg',board_frames,tiles,['Actual AI reference source','Native C1 (old actual carrier)','Prior all-film joined carrier (historical fit)','New actual evaluated lattice (blue; 72x72, sparse rows)','Actual editable underlying radial-control lattice (green; neck separate)','New fixed-marker fitted joined neutral clay','Source contour red | prior joined gold | new cyan (observable ear-excluded ROI)'],rows,'Manju: one fixed-marker-camera connected carrier','Unqualified rear cameras marked prior! ; shapes not adjusted per frame. Historical clip, no new blind source.',True)
board('actual-legacy-board.jpg',pre['frame_split']['historic_diag'],legtiles,['Actual source old camera registration','Native C1 (same legacy transform)','Prior joined old (same transform)','New fixed-marker fit (same transform)','Source red / old joined gold / new cyan (legacy valid ROI)'],legacy,'Manju: exact prior eight-camera diagnostic (approximate yaw)','Same old source masks and ROI y25..298. Different camera system from training; no per-view corrections added.',False)
means={}
for split in ('train','shape-only-held'):
 q=[x for x in rows if x['split']==split and x['cameraQualified']]
 means[split]={k:{m:{v:float(np.mean([r['arms'][k][m][v]for r in q]))for v in ('symmetricContourPx','iouObservedROI')}for m in ('ear_omitted','all_observable_down_to_chin')}for k in marker}
legacy_mean={k:{v:float(np.mean([r['arms'][k][v]for r in legacy]))for v in ('symmetricContourPx','iouObservedROI')}for k in hist}
out={'scope':'Real fixed camera shape-only comparison. Same clip, all-film previous baselines not independent holdout. Raw candidate standard GLB decoded, single shape with independent common camera, no per-frame fitting; exact legacy prior camera evaluation separate. Diagnostic untrusted rear uses old approximate cameras only, not evidence of calibrated pose. True neck below collar remains unobserved. C1 scale normalized528 vs new520; legacy registration exact old one-time crown transform; marker new raw world is never post-fit realigned.','source_sha256':strict_expected,'physical':physical,'marker_means':means,'legacy_means':legacy_mean,'marker_rows':rows,'legacy_rows':legacy,'boards':{f:sha(D/f)for f in ('actual-marker-board.jpg','actual-legacy-board.jpg')}}
(D/'actual-evaluation.json').write_text(json.dumps(out,indent=2)+'\n')
print('means',json.dumps(means,indent=2),'legacy',legacy_mean,flush=True)
