"""Actual raw GLB before/after on fixed camera and conservative source neck support."""
from common import *
import argparse,os,sys,time,collections,importlib.util
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import binary_fill_holes,binary_dilation
sys.path.insert(0,str(D/'pinned-fit'));from head_neck import before_collar
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--renderer',type=Path,required=True);a=p.parse_args();S=a.source;R=a.renderer
assert sha(S/'marker-head-joined.glb')==CFG['source_glb_sha256']and sha(S/'acquisition.npz')==CFG['acquisition_sha256']and sha(S/'actual-evaluation.json')==CFG['prior_receipt_sha256']and sha(R/'render-actual.py')==CFG['prior_renderer_sha256']
freeze=json.loads((D/'candidate-freeze.json').read_text());assert sha(D/'candidate.glb')==freeze['candidate_sha256'];t0=time.monotonic();sys.path.insert(0,str(S/'pinned/base/qa'));from mesh_report import mesh_report
# Reuse verified historic renderer, but never execute its main or overwrite its outputs.
os.chdir(R);spec=importlib.util.spec_from_file_location('frozen_renderer',R/'render-actual.py');ra=importlib.util.module_from_spec(spec);spec.loader.exec_module(ra);os.chdir(D);ra.W,ra.H=310,400
raw={'A':read_glb(S/'marker-head-joined.glb'),'B':read_glb(D/'candidate.glb')};A,B=raw['A'],raw['B'];P0,P1=A['P'],B['P'];F=A['F'].astype(int);assert np.array_equal(A['F'],B['F'])and np.array_equal(A['UV'],B['UV'])and A['json_raw']==B['json_raw'];assert np.array_equal(P0.reshape(73,73,3)[:61],P1.reshape(73,73,3)[:61])and np.array_equal(P0[:,1],P1[:,1]);assert np.array_equal(A['N'].reshape(73,73,3)[:60],B['N'].reshape(73,73,3)[:60]);assert np.array_equal(A['N'].reshape(73,73,3)[72],B['N'].reshape(73,73,3)[72]);
# Same welded identity classes across arms, no count-only substitution.
w0,rep,iv=np.unique(P0,axis=0,return_index=True,return_inverse=True);iv=iv.reshape(-1);w1=P1[rep];assert np.array_equal(P1,w1[iv])and len(np.unique(P1,axis=0))==len(w0);f=iv[F];rows=rep[f]//73;E=collections.defaultdict(list)
for i,g in enumerate(f):
 for a0,b0 in zip(g,np.roll(g,-1)):E[tuple(sorted((int(a0),int(b0))))].append(i)
assert all(len(v)==2 for v in E.values());edge=np.array(list(E));adj=np.array(list(E.values()));local=(rows[adj].max((1,2))>=59)&(rows[adj].max((1,2))<72);assert local.any();physical={};angles={}
for k,W in [('A',w0),('B',w1)]:
 g=W[f].astype(float);fn=np.cross(g[:,1]-g[:,0],g[:,2]-g[:,0]);areas=np.linalg.norm(fn,axis=1);assert areas.min()>0;n=fn/areas[:,None];di=np.degrees(np.arccos(np.clip(np.sum(n[adj[:,0]]*n[adj[:,1]],1),-1,1)));angles[k]=di[local];N=raw[k]['N'];m=mesh_report(raw[k]['P'],F);physical[k]={'mesh_report':m,'rawVertices':len(raw[k]['P']),'weldedVertices':len(W),'triangles':len(f),'edges':len(E),'Euler':len(W)-len(E)+len(f),'normal_length_min_max':[float(np.linalg.norm(N,axis=1).min()),float(np.linalg.norm(N,axis=1).max())],'min_triangle_area_H2':float(areas.min()/2),'neck_fixed_edges':int(local.sum()),'neck_p95_deg':float(np.percentile(di[local],95)),'neck_max_deg':float(di[local].max()),'neck_above40':int((di[local]>40).sum())};print('physical',k,physical[k],flush=True)
new_sharp=np.flatnonzero((angles['A']<=40)&(angles['B']>40));local_edge=edge[local];physical['new_neck_gt40_edge_count']=len(new_sharp);physical['new_neck_gt40_edges']=[{'raw_representatives':[int(x)for x in rep[local_edge[i]]],'baseline_deg':float(angles['A'][i]),'candidate_deg':float(angles['B'][i])}for i in new_sharp]
# Exact triangle-edge/plane intersection by frozen raw metric y. No surface resampling.
raw_edges=np.unique(np.sort(np.vstack([F[:,[i,(i+1)%3]]for i in range(3)]),axis=1),axis=0);H=CFG['H'];px={k:raw[k]['P'].astype(float)*H for k in raw};
def section(k,y,yaw=None):
 P=px[k];down=-P[:,1];l,r=raw_edges.T;hit=(np.minimum(down[l],down[r])<=y)&(np.maximum(down[l],down[r])>y);l,r=l[hit],r[hit];assert len(l);q=(y-down[l])/(down[r]-down[l]);X=P[l]+q[:,None]*(P[r]-P[l]);
 if yaw is None:return [float(X[:,0].max()-X[:,0].min()),float(X[:,2].max()-X[:,2].min())]
 rad=np.radians(yaw);c=CFG['fixed_cameras'];ox=c['axis']+c['rigid_x_offset_px']*np.cos(rad)-c['surface_center_z_px']*np.sin(rad);u=ox+X[:,0]*np.cos(rad)-X[:,2]*np.sin(rad);return [float(u.min()),float(u.max())]
widths={k:[{'yH':float(v),'x_width_px':section(k,H*v)[0],'z_depth_px':section(k,H*v)[1]}for v in np.linspace(CFG['neck_section_yH'][0],CFG['neck_section_yH'][1],12)]for k in raw};wratio={k:widths[k][-1]['x_width_px']/widths[k][0]['x_width_px']for k in raw};flare=(max(0,wratio['A']-1)-max(0,wratio['B']-1))/max(1e-12,wratio['A']-1);lower_ratio=widths['B'][-1]['x_width_px']/widths['A'][-1]['x_width_px'];print('mechanical flare',wratio,flare,lower_ratio,flush=True)
# Existing whole-head fixed-marker region and same qualified cameras, exact old comparison.
pre=json.loads((S/'preflight.json').read_text());L=CFG['neck_limits'];top=CFG['top'];acq=np.load(S/'acquisition.npz');ids={int(v):i for i,v in enumerate(acq['frames'])};M=acq['mask'];RGB=acq['rgb'];ys=acq['yaw'];trust=acq['trust'];
def marker_valid(yaw,cam):
 y,x=np.mgrid[:400,:310];hh=(y-top/2)/260;common=(hh>=3/520)&(hh<(520-2)/520);v=common.copy();ear=(hh>=.55)&(hh<=.84);t=abs((yaw+180)%360-180)
 if t<28 or t>152:v&=~ear
 elif t<66 or t>120:v&=~(ear&((x>cam['centerX'])if yaw%360<180 else(x<cam['centerX'])))
 return common,v
def observed_neck(frame,yaw):
 m=M[ids[frame]][top:];y=np.arange(int(min(L['front'],L['back'])-.2*H),int(max(L['front'],L['back'])))+.5;start=int(y[0]);left=np.where(m.any(1),m.argmax(1),np.nan)[start:start+len(y)];right=np.where(m.any(1),m.shape[1]-m[:,::-1].argmax(1),np.nan)[start:start+len(y)];ee=np.array([left,right]);rad=np.radians(yaw);c=CFG['fixed_cameras'];origin=c['axis']+c['rigid_x_offset_px']*np.cos(rad);e=ee-origin;ss=np.sin(rad);fac=(ss>.25,ss<-.25);ok=np.array([(y>L['chin'])&(y<(L['front']if f else L['back']))for f in fac])&before_collar(e,y,H)&np.isfinite(e)&(np.abs(np.gradient(np.nan_to_num(e),axis=1))<.6);out=[]
 for j,i in zip(*np.nonzero(ok)):
  v={k:section(k,y[i],yaw)[j]for k in raw};a0=float(ee[j,i]);out.append({'side':'left'if j==0 else'right','row_down_px':float(y[i]),'source_px':a0,'A':v['A'],'B':v['B'],'A_abs_error':abs(v['A']-a0),'B_abs_error':abs(v['B']-a0)})
 return out
# Actual visible evaluated lattice, not low cage; same topology.
K=np.arange(73*73).reshape(73,73);wire_edges=[]
for r in list(range(3,60,3))+list(range(60,72)):
 for j in range(72):wire_edges.append((K[r,j],K[r,j+1]))
for j in range(0,72,3):
 for r in range(71):wire_edges.append((K[r,j],K[r+1,j]))
wire_edges=np.asarray(wire_edges)
def wire(P,depth,cam):
 xy,z,_=ra.project(P,cam);out=np.zeros(depth.shape,bool);h,ww=depth.shape
 for i,j in wire_edges:
  d=xy[j]-xy[i];n=max(2,int(np.linalg.norm(d)*3)+1);s=np.linspace(0,1,n);v=xy[i]+s[:,None]*d;zz=z[i]+s*(z[j]-z[i]);x=np.floor(v[:,0]).astype(int);y=np.floor(v[:,1]).astype(int);good=(x>=0)&(x<ww)&(y>=0)&(y<h);x,y,zz=x[good],y[good],zz[good];good=np.isfinite(depth[y,x])&(zz>=depth[y,x]-.004);out[y[good],x[good]]=True
 return out
p_scaled={k:raw[k]['P'].astype(float)*(260/264)for k in raw};records=[];tiles={};old=json.loads((S/'actual-evaluation.json').read_text());oldr={int(q['frame']):q for q in old['marker_rows']};collect=sorted(set(CFG['train'])|set(CFG['held'])|set(CFG['comparison_frames']))
for frame in collect:
 i=ids[frame];qualified=bool(trust[frame]);yaw=float(ys[frame])if qualified else float(ra.C['frames'][str(frame)]['yaw']);cam=camera(yaw);split='train'if frame in CFG['train']else'held'if frame in CFG['held']else'historical diagnostic';rgb=np.asarray(Image.fromarray(RGB[i]).resize((310,400),Image.Resampling.LANCZOS));src=np.asarray(Image.fromarray(M[i]).resize((310,400),Image.Resampling.NEAREST))>0;common,valid=marker_valid(yaw,cam);rec={'frame':int(frame),'yaw':yaw,'cameraQualified':qualified,'split':split,'source_mask_sha256':arr_hash(M[i]),'camera':cam,'neck_observed':observed_neck(frame,yaw)if qualified else [],'whole':{}};render={}
 for k in raw:
  clay,mask,depth,_=ra.raster(p_scaled[k],F,raw[k]['N'].astype(float),cam);mask=binary_fill_holes(mask);rec['whole'][k]={'ear_omitted':ra.metrics(src,mask,valid),'all_observable_down_to_chin':ra.metrics(src,mask,common)};render[k]=(clay,mask,depth)
 if frame in oldr:
  for region in ['ear_omitted','all_observable_down_to_chin']:
   prior=oldr[frame]['arms']['marker-new'][region];now=rec['whole']['A'][region];assert abs(now['symmetricContourPx']-prior['symmetricContourPx'])<1e-12 and abs(now['iouObservedROI']-prior['iouObservedROI'])<1e-12,(frame,region,now,prior)
 if frame in CFG['comparison_frames']:
  aw,bw=[wire(p_scaled[k],render[k][2],cam)for k in ['A','B']];ww=[]
  for k,mask in [('A',aw),('B',bw)]:z=(render[k][0]*.82+255*.18).astype(np.uint8);z[mask]=[27,136,201];ww.append(z)
  comp=(rgb*.50+255*.50).astype(np.uint8);comp[binary_dilation(ra.edge(src)&valid)]=[222,38,44];comp[ra.edge(render['A'][1])&valid]=[224,151,12];comp[ra.edge(render['B'][1])&valid]=[0,173,213]
  # Draw only actual source-qualified neck-edge support, not collar outline below it.
  for dr in rec['neck_observed']:
   y=int(round((top+dr['row_down_px'])/2));
   for k,col in [('source_px',(222,38,44)),('A',(224,151,12)),('B',(0,173,213))]:
    x=int(round(dr[k]/2));
    if 0<=y<400 and 0<=x<310:comp[y,x]=col
  tiles[frame]=[rgb,render['A'][0],render['B'][0],*ww,comp]
 records.append(rec);print('view',frame,split,'support',len(rec['neck_observed']),'whole',*[round(rec['whole'][k]['ear_omitted']['symmetricContourPx'],3)for k in raw],flush=True)
# Actual same-camera fixed shape-only held metrics (prior mapped baseline exact).
metrics={}
for split in ['train','held']:
 z=[r for r in records if r['split']==split and r['cameraQualified']];obs=[q for r in z for q in r['neck_observed']];metrics[split]={'views':len(z),'neck_observable_views':sum(bool(r['neck_observed'])for r in z),'neck_observable_slots':len(obs),'neck_mae_px':{k:float(np.mean([q[k+'_abs_error']for q in obs]))if obs else None for k in raw},'neck_p95_px':{k:float(np.percentile([q[k+'_abs_error']for q in obs],95))if obs else None for k in raw},'whole':{k:{m:{v:float(np.mean([r['whole'][k][m][v]for r in z]))for v in ('symmetricContourPx','iouObservedROI')}for m in ('ear_omitted','all_observable_down_to_chin')}for k in raw}}
T=CFG['thresholds'];h=metrics['held'];ma=h['neck_mae_px'];red=(ma['A']-ma['B'])/ma['A']if ma['A']not in (None,0)and ma['B']is not None else None;physg=('zeroArea','openEdges','overSharedEdges','wronglyTurnedEdges','folds','selfCrossings');gates={'protected_mesh_attributes_and_same_topology':True,'raw_physical_gate':all(physical['B']['mesh_report'][k]==0 for k in physg)and physical['B']['Euler']==2,'mechanical_flare':flare>=T['flare_excess_reduction_min']and wratio['B']<=T['candidate_flare_ratio_max']and lower_ratio<=T['lower_width_ratio_max'],'held_neck_support':h['neck_observable_slots']>=T['held_neck_min_eligible_edge_samples']and h['neck_observable_views']>=T['held_neck_min_qualified_views'],'held_neck_error':red is not None and red>=T['held_neck_error_reduction_min'],'held_whole_contour_nonregression':h['whole']['B']['ear_omitted']['symmetricContourPx']<=h['whole']['A']['ear_omitted']['symmetricContourPx']+T['held_whole_contour_nonregression_max_px'],'physical_neck_curvature':physical['B']['neck_p95_deg']<=physical['A']['neck_p95_deg']+T['neck_dihedral_p95_nonregression_max_deg']and physical['B']['neck_max_deg']<=T['neck_dihedral_max_deg']and len(new_sharp)<=T['neck_dihedral_new_gt40_max']}
# Full actual fixed camera clay/wire comparison.
font=lambda s:ImageFont.load_default(size=s);frames=CFG['comparison_frames'];W=260;hh=335;gap=27;labels=['Actual source design (AI video)','A · archived actual neutral clay','B · local collar-aware neck neutral clay','A · actual visible evaluated lattice','B · actual visible evaluated lattice','Source red | A gold | B cyan, common observed ROI + qualified neck edges']
im=Image.new('RGB',(W*len(frames),84+len(labels)*(hh+gap)+35),'#f8f6f0');dr=ImageDraw.Draw(im);dr.text((8,5),'Manju · fixed-seam collar-aware local neck repair',font=font(27),fill='#15283a');dr.text((8,36),f"Actual matched input | technical gates {sum(gates.values())}/{len(gates)} | same head geometry/indices; not whole-art acceptance",font=font(18),fill='#15283a')
for j,frame in enumerate(frames):r=next(q for q in records if q['frame']==frame);dr.text((j*W+8,63),f"f{frame:03} | {r['yaw']:+.1f}°"+(' prior!'if not r['cameraQualified']else''),font=font(16),fill='#15283a')
for i,l in enumerate(labels):
 y=84+i*(hh+gap);dr.text((8,y+4),l,font=font(18),fill='#15283a')
 for j,v in enumerate(frames):im.paste(Image.fromarray(tiles[v][i]).resize((W,hh),Image.Resampling.LANCZOS),(j*W,y+gap))
dr.text((8,im.height-28),'Rear prior is unqualified; source below collar is unknown. Actual clay/wire from exact GLBs, not generated renders.',font=font(16),fill='#15283a');im.save(D/'actual-neck-comparison.jpg',quality=90,subsampling=0)
# Neck zooms + true orthogonal actual model wire/clay, no inferred rear source.
nh=114;WW=260*len(frames);im=Image.new('RGB',(WW,76+4*(nh+25)+2*(256+25)+35),'#f8f6f0');dr=ImageDraw.Draw(im);dr.text((8,6),'Manju · local neck shape and native lattice',font=font(27),fill='#15283a');dr.text((8,40),'Same crop in each paired source view; true lower cut is unobserved.',font=font(17),fill='#15283a')
for j,frame in enumerate(frames):r=next(q for q in records if q['frame']==frame);x=r['camera']['centerX'];dr.text((j*260+8,58),f"f{frame:03} {r['yaw']:+.1f}°"+(' prior!'if not r['cameraQualified']else''),font=font(15),fill='#15283a')
for i,(label0,ii)in enumerate([('Source visible neck / collar (unknown below)',0),('A actual before / depth-tested wire',3),('B actual after / depth-tested wire',4),('Common source-support overlay',5)]):
 y=76+i*(nh+25);dr.text((8,y+3),label0,font=font(17),fill='#15283a')
 for j,frame in enumerate(frames):r=next(q for q in records if q['frame']==frame);x=r['camera']['centerX'];q=Image.fromarray(tiles[frame][ii]);roi=(round(x)-90,int(top/2+.90*H/2),round(x)+90,int(top/2+1.105*H/2));v=q.crop(roi).resize((260,nh),Image.Resampling.LANCZOS);im.paste(v,(j*260,y+25))
for i,k in enumerate(['A','B']):
 y=76+4*(nh+25)+i*(256+25);dr.text((8,y+3),f'{k} exact orthographic 0° / 45° / 90° / 180° / 270° — actual clay + visible raw lattice',font=font(17),fill='#15283a')
 for j,yaw in enumerate(CFG['fixed_orthos']):
  cam={'yaw':yaw,'centerX':155.,'centerY':(top/2-180)/264};cl,m,de,_=ra.raster(p_scaled[k],F,raw[k]['N'].astype(float),cam);wi=wire(p_scaled[k],de,cam);cl[wi]=[25,130,195];v=Image.fromarray(cl).resize((260,256),Image.Resampling.LANCZOS);im.paste(v,(j*260,y+25))
dr.text((8,im.height-26),'True orthographic rear is a geometry diagnostic only, not recovered ground truth. Head rows 0–60 unchanged.',font=font(15),fill='#15283a');im.save(D/'actual-neck-detail.jpg',quality=90,subsampling=0)
r={'source_sha256':CFG['source_glb_sha256'],'candidate_sha256':freeze['candidate_sha256'],'candidate_freeze_sha256':sha(D/'candidate-freeze.json'),'source_prior_actual_metrics_sha256':CFG['prior_receipt_sha256'],'actual_baseline_replayed_equal_for_common_old_frames':True,'physical':physical,'mechanical_width_sections':widths,'mechanical_flare_ratio_A_B':wratio,'mechanical_flare_excess_reduction':flare,'lower_width_ratio_B_over_A':lower_ratio,'metrics':metrics,'held_neck_error_reduction':red,'gates':gates,'numeric_verdict':'pass'if all(gates.values())else'reject','rows':records,'actual_boards':{k:sha(D/k)for k in ['actual-neck-comparison.jpg','actual-neck-detail.jpg']},'scope':'One role-local fixed-seam repair, same previously observed clip and fixed shape-only split, exact prior cameras, no new hidden truth, no whole-head art pass. Actual CPU clay/wire and strict noncoplanar intersection gate, not native rig animation proof.','elapsed_seconds':time.monotonic()-t0};(D/'result.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({k:r[k]for k in ['mechanical_flare_ratio_A_B','mechanical_flare_excess_reduction','lower_width_ratio_B_over_A','metrics','held_neck_error_reduction','gates','numeric_verdict','actual_boards','elapsed_seconds']},indent=2),flush=True)
