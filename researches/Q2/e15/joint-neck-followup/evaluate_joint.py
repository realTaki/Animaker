"""Immutable A/B/C actual readback using fixed registered source and geometry cameras."""
from geometry import *
import argparse,os,time,importlib.util
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes,binary_dilation
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--baseline-b',type=Path,required=True);p.add_argument('--renderer',type=Path,required=True);a=p.parse_args();S0=a.source;B0=a.baseline_b;R0=a.renderer
assert sha(S0/'marker-head-joined.glb')==CFG['source_glb_sha256']and sha(S0/'acquisition.npz')==CFG['acquisition_sha256']and sha(S0/'actual-evaluation.json')==CFG['prior_receipt_sha256']and sha(B0/'candidate.glb')==CFG['B_candidate_sha256']and sha(B0/'result.json')==CFG['prior_B_result_sha256']and sha(R0/'render-actual.py')==CFG['prior_renderer_sha256']
freeze=json.loads((D/'candidate-freeze.json').read_text());assert sha(D/'candidate.glb')==freeze['candidate_sha256'];t0=time.monotonic()
sys.path.insert(0,str(S0/'pinned/base/qa'));from mesh_report import mesh_report
os.chdir(R0);spec=importlib.util.spec_from_file_location('frozen_renderer',R0/'render-actual.py');ra=importlib.util.module_from_spec(spec);spec.loader.exec_module(ra);os.chdir(D);ra.W,ra.H=310,400
raw={'A':read_glb(S0/'marker-head-joined.glb'),'B':read_glb(B0/'candidate.glb'),'C':read_glb(D/'candidate.glb')};A,B,C=raw.values();g=Geometry(A);F=g.F;K=g.K;rep=g.rep;iv=g.iv
E=g.edges;adj=g.adj;f=g.f
protected=~np.any(g.K!=0,axis=(1,2));changed=np.any(A['P']!=C['P'],axis=1);incidence=np.zeros(len(rep),bool);incidence[f[np.any(changed[F],axis=1)].ravel()]=True
protectN=~incidence[iv]
assert np.array_equal(A['P'][protected],C['P'][protected])and np.array_equal(A['N'][protectN],C['N'][protectN])and np.array_equal(A['P'][:,1],C['P'][:,1]);assert np.array_equal(A['P'].reshape(73,73,3)[:49],C['P'].reshape(73,73,3)[:49])
for k,x in raw.items():
 assert np.array_equal(x['F'],A['F'])and np.array_equal(x['UV'],A['UV'])and x['json_raw']==A['json_raw'] and np.array_equal(x['P'],x['P'][rep][iv])and len(np.unique(x['P'],axis=0))==len(rep)
physical={};angles={}
for k,x in raw.items():
 p=x['P'][rep].astype(float);tri=p[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(n,axis=1);nr=n/area[:,None];di=np.degrees(np.arccos(np.clip(np.sum(nr[adj[:,0]]*nr[adj[:,1]],1),-1,1)))
 angles[k]={name:di[m]for name,m in [('neck',g.neck),('joint',g.joint)]}
 d=mesh_report(x['P'],F);physical[k]={'mesh_report':d,'rawVertices':len(x['P']),'weldedVertices':len(rep),'triangles':len(f),'Euler':len(rep)-len(E)+len(f),'normal_length_min_max':[float(np.linalg.norm(x['N'],axis=1).min()),float(np.linalg.norm(x['N'],axis=1).max())],'min_triangle_area_H2':float(area.min()/2)}
 for name,m in [('neck',g.neck),('joint',g.joint)]:
  v=di[m];physical[k][name]={'edges':int(m.sum()),'p95_deg':float(np.percentile(v,95)),'max_deg':float(v.max()),'above40':int((v>40).sum())}
 print('physical',k,physical[k],flush=True)
sharp={}
for k in ['B','C']:
 sharp[k]={}
 for name,m in [('neck',g.neck),('joint',g.joint)]:
  a0=angles['A'][name];a1=angles[k][name];q=np.flatnonzero((a0<=40)&(a1>40));ee=E[m]
  sharp[k][name]=[{'raw_vertices':[int(x)for x in rep[ee[i]]],'A_deg':float(a0[i]),'candidate_deg':float(a1[i])}for i in q]
Rpx={k:x['P'].astype(float)*H for k,x in raw.items()}
def section(k,y,yaw=None):
 P=Rpx[k];down=-P[:,1];l,r=g.rawedges.T;hit=(np.minimum(down[l],down[r])<=y)&(np.maximum(down[l],down[r])>y);l,r=l[hit],r[hit];assert len(l);q=(y-down[l])/(down[r]-down[l]);p=P[l]+q[:,None]*(P[r]-P[l])
 if yaw is None:return [float(np.ptp(p[:,0])),float(np.ptp(p[:,2]))]
 ox,vec=camera_raw(yaw);u=ox+p@vec;return [float(u.min()),float(u.max())]
widths={k:[{'yH':float(v),'x_width_px':section(k,H*v)[0],'z_depth_px':section(k,H*v)[1]}for v in np.linspace(*CFG['neck_section_yH'],12)]for k in raw};wratio={k:w[-1]['x_width_px']/w[0]['x_width_px']for k,w in widths.items()};flarered={k:(max(0,wratio['A']-1)-max(0,wratio[k]-1))/max(1e-12,wratio['A']-1)for k in ('B','C')};lowratio={k:widths[k][-1]['x_width_px']/widths['A'][-1]['x_width_px']for k in ('B','C')}
# Exact same previous A/B evaluation and prior source/camera projection; C scored after freeze.
top=CFG['top'];acq=np.load(S0/'acquisition.npz');ids={int(v):i for i,v in enumerate(acq['frames'])};M=acq['mask'];RGB=acq['rgb'];ys=acq['yaw'];trust=acq['trust']
prior=json.loads((B0/'result.json').read_text());old={x['frame']:x for x in prior['rows']}
def marker_valid(yaw,cam):
 y,x=np.mgrid[:400,:310];hh=(y-top/2)/260;common=(hh>=3/520)&(hh<(520-2)/520);v=common.copy();ear=(hh>=.55)&(hh<=.84);t=abs((yaw+180)%360-180)
 if t<28 or t>152:v&=~ear
 elif t<66 or t>120:v&=~(ear&((x>cam['centerX'])if yaw%360<180 else(x<cam['centerX'])))
 return common,v
def edge_obs(frame,yaw):
 c=CFG['fixed_cameras'];ori=c['axis']+c['rigid_x_offset_px']*np.cos(np.radians(yaw))
 oo=observations(M[ids[frame]][top:],yaw,ori);out=[]
 for group,j,y,s in oo:
  v={k:section(k,y,yaw)[j]for k in raw};out.append({'group':group,'side':'left'if j==0 else'right','row_down_px':y,'source_px':s,**v,**{k+'_abs_error':abs(v[k]-s)for k in raw}})
 return out
G=np.arange(73*73).reshape(73,73);we=[]
for r in list(range(3,48,3))+list(range(48,72)):
 for j in range(72):we.append((G[r,j],G[r,j+1]))
for j in range(0,72,3):
 for r in range(71):we.append((G[r,j],G[r+1,j]))
def wire(P,depth,cam):
 xy,z,_=ra.project(P,cam);out=np.zeros(depth.shape,bool);h,w=depth.shape
 for i,j in we:
  d=xy[j]-xy[i];s=np.linspace(0,1,max(2,int(np.linalg.norm(d)*3)+1));v=xy[i]+s[:,None]*d;zz=z[i]+s*(z[j]-z[i]);x=np.floor(v[:,0]).astype(int);y=np.floor(v[:,1]).astype(int);good=(x>=0)&(x<w)&(y>=0)&(y<h);x,y,zz=x[good],y[good],zz[good];good=np.isfinite(depth[y,x])&(zz>=depth[y,x]-.004);out[y[good],x[good]]=True
 return out
scaled={k:x['P'].astype(float)*(260/264)for k,x in raw.items()};records=[];tiles={}
for frame in sorted(set(CFG['train'])|set(CFG['held'])|set(CFG['comparison_frames'])):
 i=ids[frame];q=bool(trust[frame]);yaw=float(ys[frame])if q else float(ra.C['frames'][str(frame)]['yaw']);cam=camera(yaw);split='train'if frame in CFG['train']else'held'if frame in CFG['held']else'historical diagnostic'
 rgb=np.asarray(Image.fromarray(RGB[i]).resize((310,400),Image.Resampling.LANCZOS));src=np.asarray(Image.fromarray(M[i]).resize((310,400),Image.Resampling.NEAREST))>0
 common,valid=marker_valid(yaw,cam);rec={'frame':frame,'yaw':yaw,'cameraQualified':q,'split':split,'edges':edge_obs(frame,yaw)if q else[],'whole':{}};render={}
 for k in raw:
  cl,ma,de,_=ra.raster(scaled[k],F,raw[k]['N'].astype(float),cam);ma=binary_fill_holes(ma);rec['whole'][k]={'ear_omitted':ra.metrics(src,ma,valid),'all_observable_down_to_chin':ra.metrics(src,ma,common)};render[k]=(cl,ma,de)
 if frame in old:
  priorrow=old[frame]
  for k in ['A','B']:
   for roi in ['ear_omitted','all_observable_down_to_chin']:
    for metric in ['symmetricContourPx','iouObservedROI']:assert abs(rec['whole'][k][roi][metric]-priorrow['whole'][k][roi][metric])<1e-12,(frame,k,roi)
  oo=[x for x in rec['edges']if x['group']=='neck'];assert len(oo)==len(priorrow['neck_observed'])
  for p0,p1 in zip(oo,priorrow['neck_observed']):
   assert p0['side']==p1['side']and p0['row_down_px']==p1['row_down_px'] and p0['source_px']==p1['source_px']
   for k in ['A','B']:assert abs(p0[k]-p1[k])<1e-9
 if frame in CFG['comparison_frames']:
  ws=[]
  for k in raw:
   c0=(render[k][0]*.82+255*.18).astype(np.uint8);c0[wire(scaled[k],render[k][2],cam)]=[27,136,201];ws.append(c0)
  ov=(rgb*.50+255*.50).astype(np.uint8);ov[binary_dilation(ra.edge(src)&valid)]=[222,38,44]
  colors={'source_px':(222,38,44),'A':(224,151,12),'B':(169,75,180),'C':(0,173,213)}
  for k in raw:ov[ra.edge(render[k][1])&valid]=colors[k]
  for e in rec['edges']:
   y=int(round((top+e['row_down_px'])/2))
   for k,col in colors.items():
    x=int(round(e[k]/2))
    if 0<=y<400 and 0<=x<310:ov[y,x]=col
  tiles[frame]=[rgb,*[render[k][0]for k in raw],*ws,ov]
 records.append(rec)
 print('view',frame,split,'jaw/neck',*[sum(e['group']==k for e in rec['edges'])for k in ('jaw','neck')],'whole',*[round(rec['whole'][k]['ear_omitted']['symmetricContourPx'],3)for k in raw],flush=True)
metrics={}
for split in ['train','held']:
 rr=[r for r in records if r['split']==split and r['cameraQualified']]
 metrics[split]={'views':len(rr)}
 for group in ['neck','jaw']:
  oo=[x for r in rr for x in r['edges']if x['group']==group];assert oo;metrics[split][group]={'observable_views':sum(any(x['group']==group for x in r['edges'])for r in rr),'slots':len(oo),'MAE_px':{k:float(np.mean([v[k+'_abs_error']for v in oo]))for k in raw},'p95_px':{k:float(np.percentile([v[k+'_abs_error']for v in oo],95))for k in raw}}
 metrics[split]['whole']={k:{roi:{m:float(np.mean([r['whole'][k][roi][m]for r in rr]))for m in ['symmetricContourPx','iouObservedROI']}for roi in ['ear_omitted','all_observable_down_to_chin']}for k in raw}
# Direct held numerical gates exactly frozen.
T=CFG['thresholds'];h=metrics['held'];n=h['neck'];j=h['jaw'];wh=h['whole'];m=n['MAE_px'];red=(m['A']-m['C'])/m['A']
gates={'protected_mesh_attributes_and_same_topology':True,'raw_physical_gate':all(physical['C']['mesh_report'][k]==0 for k in ['zeroArea','openEdges','overSharedEdges','wronglyTurnedEdges','folds','selfCrossings'])and physical['C']['Euler']==2 and physical['C']['mesh_report']['volume']>0,
'mechanical_flare':flarered['C']>=T['flare_excess_reduction_min']and wratio['C']<=T['candidate_flare_ratio_max']and lowratio['C']<=T['lower_width_ratio_max'],
'held_neck_support':n['slots']>=T['held_neck_min_eligible_edge_samples']and n['observable_views']>=T['held_neck_min_qualified_views'],
'held_neck_error':red>=T['held_neck_error_reduction_min'],'held_jaw_nonregression':j['MAE_px']['C']<=j['MAE_px']['A']+T['held_jaw_nonregression_max_px'],
'held_whole_contour_nonregression':wh['C']['ear_omitted']['symmetricContourPx']<=wh['A']['ear_omitted']['symmetricContourPx']+T['held_whole_contour_nonregression_max_px'],
'physical_neck_curvature':physical['C']['neck']['p95_deg']<=physical['A']['neck']['p95_deg']+T['neck_dihedral_p95_nonregression_max_deg']and physical['C']['neck']['max_deg']<=T['neck_dihedral_max_deg']and len(sharp['C']['neck'])<=T['neck_dihedral_new_gt40_max'],
'physical_joint_curvature':physical['C']['joint']['p95_deg']<=physical['A']['joint']['p95_deg']+T['joint_dihedral_p95_nonregression_max_deg']and len(sharp['C']['joint'])<=T['joint_dihedral_new_gt40_max']}
font=lambda x:ImageFont.load_default(size=x);frames=CFG['comparison_frames'];W=240;HH=310;gap=24
labels=['Actual source (same AI video)','A archived joined carrier / clay','B lower-only correction / clay (rejected)','C joint correction / clay','A true visible native lattice','B true visible native lattice','C true visible native lattice','Source red | A gold | B purple | C cyan']
im=Image.new('RGB',(W*len(frames),85+len(labels)*(HH+gap)+29),'#f8f6f0');dr=ImageDraw.Draw(im)
dr.text((8,5),'Manju · joint lower-face / neck continuity',font=font(25),fill='#15283a');dr.text((8,34),f'Actual matched source/GLB | C technical gates {sum(gates.values())}/{len(gates)} | historic held, not whole-head art',font=font(17),fill='#15283a')
for x,frame in enumerate(frames):
 r=next(z for z in records if z['frame']==frame);dr.text((x*W+8,62),f"f{frame:03} {r['yaw']:+.1f}°"+(' prior'if not r['cameraQualified']else''),font=font(16),fill='#15283a')
for i,lab in enumerate(labels):
 y=85+i*(HH+gap);dr.text((8,y+3),lab,font=font(16),fill='#15283a')
 for x,frame in enumerate(frames):im.paste(Image.fromarray(tiles[frame][i]).resize((W,HH),Image.Resampling.LANCZOS),(x*W,y+gap))
dr.text((8,im.height-24),'Fixed actual CPU triangle clay/lattice. Rear source unqualified; collar below visible edges uncertain.',font=font(15),fill='#15283a')
im.save(D/'actual-joint-comparison.jpg',quality=88,subsampling=0)
# Local neck crops maintain aspect. True model orthos fixed separate from nominal source-camera board.
W=240;NH=80;OH=310;gap=24;LL=[('Source jaw and visible neck',0),('A clay',1),('B clay',2),('C clay',3),('Source-support overlay',7)]
im=Image.new('RGB',(W*len(frames),75+len(LL)*(NH+gap)+3*(OH+gap)+30),'#f8f6f0');dr=ImageDraw.Draw(im);dr.text((8,5),'Actual transition detail and orthogonal lattice',font=font(25),fill='#15283a');dr.text((8,34),'Same source crop and exact actual model cameras; hidden lower cut is unknown.',font=font(16),fill='#15283a')
for x,frame in enumerate(frames):
 r=next(z for z in records if z['frame']==frame);dr.text((x*W+8,55),f"f{frame:03} {r['yaw']:+.1f}°",font=font(15),fill='#15283a')
for i,(lab,k) in enumerate(LL):
 y=75+i*(NH+gap);dr.text((8,y+3),lab,font=font(16),fill='#15283a')
 for x,frame in enumerate(frames):
  r=next(z for z in records if z['frame']==frame);cx=camera(r['yaw'])['centerX'];v=Image.fromarray(tiles[frame][k]);y0=int(top/2+.88*H/2);roi=(round(cx)-90,y0,round(cx)+90,y0+60)
  im.paste(v.crop(roi).resize((W,NH),Image.Resampling.LANCZOS),(x*W,y+gap))
for i,k in enumerate(raw):
 y=75+len(LL)*(NH+gap)+i*(OH+gap);dr.text((8,y+3),f'{k} exact orthographic 0 / 45 / 90 / 180 / 270 degrees - depth-tested wire',font=font(16),fill='#15283a')
 for x,yaw in enumerate(CFG['fixed_orthos']):
  cam={'yaw':yaw,'centerX':155.,'centerY':(top/2-180)/264};cl,m,de,_=ra.raster(scaled[k],F,raw[k]['N'].astype(float),cam);w=wire(scaled[k],de,cam);cl[w]=[25,130,195];im.paste(Image.fromarray(cl).resize((W,OH),Image.Resampling.LANCZOS),(x*W,y+gap))
dr.text((8,im.height-24),'Orthographic rear is a model diagnostic, not rebuilt ground truth.',font=font(15),fill='#15283a');im.save(D/'actual-joint-detail.jpg',quality=88,subsampling=0)
r={'source_sha256':CFG['source_glb_sha256'],'B_sha256':CFG['B_candidate_sha256'],'C_sha256':freeze['candidate_sha256'],'candidate_freeze_sha256':sha(D/'candidate-freeze.json'),'A_B_prior_exact_common_metrics':True,'physical':physical,'new_sharp_edges':sharp,'mechanical_width_sections':widths,'mechanical_flare_ratios':wratio,'mechanical_flare_excess_reduction':flarered,'lower_width_ratio_over_A':lowratio,'metrics':metrics,'held_neck_error_reduction_C_over_A':red,'gates':gates,'numeric_verdict':'pass'if all(gates.values())else'reject','rows':records,'actual_boards':{k:sha(D/k)for k in ['actual-joint-comparison.jpg','actual-joint-detail.jpg']},'scope':'Static actual native unrigged carrier; previously observed clip, train/held shape split only, estimated cameras, no unobserved neck/face truth, not entire head art.','elapsed_seconds':time.monotonic()-t0}
(D/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in r.items()if k not in ['rows','new_sharp_edges','mechanical_width_sections']},indent=2),flush=True)
