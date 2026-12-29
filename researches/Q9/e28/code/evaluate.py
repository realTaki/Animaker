"""Actual native boundary-level held diagnostics after the station selection freeze, no candidates mutated."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SRC=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);assert sha(SRC)=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409'
def rmat(axis,deg):
 a=np.deg2rad(deg);c=np.cos(a);s=np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])if axis=='X'else np.array([[c,-s,0],[s,c,0],[0,0,1]])
def stats(q):
 q=np.asarray(q);return {'rms':float(np.sqrt(np.mean(q*q))),'p95':float(np.percentile(q,95)),'max':float(q.max()),'mean':float(q.mean())}
def interp(ss,z,x):
 return np.stack([np.interp(x,ss,z[:,k])for k in range(z.shape[1])],axis=1)
def near_points_to_segments(p,z):
 a=z[:-1];b=z[1:];v=b-a;w=p[:,None,:]-a[None,:,:];t=(w*v[None,:,:]).sum(2)/np.maximum((v*v).sum(1)[None,:],1e-25);d=w-np.clip(t,0,1)[:,:,None]*v[None,:,:];return np.sqrt((d*d).sum(2).min(1))
def gap_metric(a,b,sa,sb):
 # Pointwise shared rest parameter vs geometric closest edge separately.
 q=np.linalg.norm(a-b,axis=1);near=np.r_[near_points_to_segments(a,sb),near_points_to_segments(b,sa)]
 return {'corresponding_arc_gap_mm':stats(q),'symmetric_nearest_polyline_mm':stats(near),'fraction_gap_gt_.25mm':float((q>.25).mean()),'fraction_gap_gt_.5mm':float((q>.5).mean())}
def draw_line(im,cam,z,color,width=2):
 p=cam(z/1000)[:,:2];dr=ImageDraw.Draw(im);dr.line([tuple(x)for x in p],fill=color,width=width)
def main():
 st=time.monotonic();m=PosedGLB(SRC);q=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);srcid=q['source_raw_index'];Fraw=q['F'];Lraw=q['physical_label'];sel=json.load(open(D/'selection-receipt.json'));HD=D/'held-private';HD.mkdir(exist_ok=True);results={}
 b=Image.new('RGB',(3*380,4*380+86),(243,240,235));dr=ImageDraw.Draw(b);ft=lambda n:ImageFont.load_default(size=n);dr.text((10,7),'Actual native Akane shared UV seam | boundary diagnostics, not surface retopology',font=ft(25),fill='#243849');dr.text((10,38),'Cyan dense actual source path; pink/yellow exact retained A/B side line overlays (including occluded geometry).',font=ft(16),fill='#243849')
 for j,name in enumerate(['Native dense source','A independent stations','B synchronized stations']):dr.text((380*j+7,65),name,font=ft(16),fill='#243849')
 for kk,path in enumerate([33,64]):
  z=np.load(D/f'source-private/path{path}-source.npz');p=D/f'candidate-private/path{path}-selection.npz';selection=next(x for x in sel if x['path']==path);assert sha(p)==selection['private_candidate_roster_attr_sha256'];u=np.load(p);n=int(z['n']);K=int(z['K']);s=z['arc_mm'];samp=np.r_[np.concatenate([np.linspace(s[i],s[i+1],9)[:-1]for i in range(n-1)]),s[-1]]
  raw=z['native_raw_source_index'];root='back_.L'if path==33 else'back_.R';poses={'rest':{},'H1':{root+'.002':rmat('X',13)},'H2':{root+'.002':rmat('X',-13)},'H3':{root+'.001':rmat('Z',6),root+'.003':rmat('X',-10)},'H4':{root+'.001':rmat('Z',-6),root+'.003':rmat('X',10)}}
  for nd,_,name,r in m.surfaces():
   if r['material']!=1:continue
   assert name=='Body/1';a=r['attributes'];assert np.array_equal(m.array(a['POSITION'])[raw],z['original_P'])and np.array_equal(m.array(a['JOINTS_0'])[raw],z['J'])and np.array_equal(m.array(a['WEIGHTS_0'])[raw],z['W'])and np.array_equal(m.array(a['TEXCOORD_0'])[raw],z['UV'])
  exactAttrs=True;rows={}
  for arm in ['A','B']:
   a={}
   for j in [0,1]:
    i=u[f'{arm}_{j}_roster'];assert len(i)==K and len(np.unique(i))==K and i[0]==0 and i[-1]==n-1
    for key in ['P_mm','original_P','denseW','J','W','UV','native_raw_source_index']:assert np.array_equal(u[f'{arm}_{j}_{key}'],z[key][j,i])
    UV0=interp(s,z['UV_texel'][j],samp);UV1=interp(s[i],z['UV_texel'][j,i],samp);W0=interp(s,z['denseW'][j],samp);W1=interp(s[i],z['denseW'][j,i],samp)
    a[str(j)]={'UV_texel_approximation_error':stats(np.linalg.norm(UV0-UV1,axis=1)),'dense_weight_L1_approximation_error':stats(np.abs(W0-W1).sum(1)),'exact_retained_source_P_J_W_UV':True}
   rows[arm]={'source_rest_side_attributes':a,'held_pose':{}}
  poserec={};rest=None
  for pp,(key,turn)in enumerate(poses.items()):
   pc=next(x for x in m.parts(turn=turn)if x.name=='Body/1').points;native=pc[raw]*1000
   if rest is None:
    rest=native.copy();assert np.max(abs(rest-z['P_mm']))<1e-9
   src0=interp(s,native[0],samp);src1=interp(s,native[1],samp);oracle_gap=np.linalg.norm(src0-src1,axis=1);src_disp=np.linalg.norm(native-rest,axis=2)
   poserec[key]={'actual_native_original_gap_mm':stats(oracle_gap),'actual_source_movement_max_mm':float(src_disp.max()),'actual_dense_source_arclength_mm':float(np.linalg.norm(np.diff(native[0],axis=0),axis=1).sum()),'actual_source_raw_P_pair_exact':np.array_equal(native[0],native[1])}
   for arm in ['A','B']:
    ro=[u[f'{arm}_{i}_roster']for i in (0,1)];coarse=[native[i,ro[i]]for i in (0,1)];aa=[interp(s[ro[i]],coarse[i],samp)for i in (0,1)];met=[]
    for i in [0,1]:
     true=src0 if i==0 else src1
     p0=np.linalg.norm(aa[i]-true,axis=1);geo=np.r_[near_points_to_segments(aa[i],native[i]),near_points_to_segments(true,coarse[i])]
     met.append({'same_source_dense_corresponding_arc_error_mm':stats(p0),'symmetric_nearest_source_dense_polyline_mm':stats(geo)})
    rows[arm]['held_pose'][key]={'paired_boundary':gap_metric(*aa,*coarse),'source_side_fidelity':met}
    if key in ['rest','H1']:
     # privately keep actual native posed true source path, original attributes remain unchanged
     np.savez_compressed(HD/f'path{path}-{arm}-{key}.npz',actual_native_path=native,coarse0=coarse[0],coarse1=coarse[1],arc_samples_mm=samp,side0=aa[0],side1=aa[1])
   if key in ['rest','H1']:
    # Actual original native rendered piece as base; comparison lines are diagnostic overlays, not surface crack render.
    mass=int(z['mass']);full=pc[srcid];f=Fraw[Lraw==mass];v=full[np.unique(f)];center=(v.min(0)+v.max(0))/2;span=max(np.ptp(v,axis=0))*1.18;cam=Camera(center,span,45 if path==33 else 315,0,size=(380,380));hit,_,_=raster(cam(full),f,cam.size,False);img=Image.fromarray(clay(full,f,hit,cam))
    ri=2*kk+(0 if key=='rest'else 1)
    for j,arm in enumerate(['source','A','B']):
     pic=img.copy();draw_line(pic,cam,native[0],'#20cddf',2)
     if arm!='source':
      for i,color in [(0,'#ed5b8e'),(1,'#f9c945')]:
       ro=u[f'{arm}_{i}_roster'];coarse=native[i,ro];draw_line(pic,cam,coarse,color,2);dd=ImageDraw.Draw(pic)
       for a0 in cam(coarse/1000)[:,:2]:dd.ellipse((a0[0]-1.5,a0[1]-1.5,a0[0]+1.5,a0[1]+1.5),fill=color)
     b.paste(pic,(j*380,86+ri*380));dr.text((j*380+5,86+ri*380+7),f'actual path{path} {key}',font=ft(14),fill='#243849')
  for arm in ['A','B']:
   restgap=rows[arm]['held_pose']['rest']['paired_boundary']['corresponding_arc_gap_mm']
   for key,a in rows[arm]['held_pose'].items():a['actual_gap_excess_vs_rest_mm']={k:a['paired_boundary']['corresponding_arc_gap_mm'][k]-restgap[k]for k in ['rms','max']}
  results[str(path)]={'source_path':path,'source_N':n,'retained_K_each':K,'same_original_retained_attributes':exactAttrs,'actual_native_poses':poserec,'arms':rows,'selection':selection}
 b.save(D/'private-actual-held-boundary-overlays.jpg',quality=91)
 # All source-level matched rosters and independent pose gates. Source-native original gap is reported and not attributed to resampling.
 gate={}
 gate['same_matched_budgets_exact_attrs']=all(d['retained_K_each']*2==d['selection']['arms'][arm]['total_retained_station_instances'] and all(v['exact_retained_source_P_J_W_UV']for v in d['arms'][arm]['source_rest_side_attributes'].values())for d in results.values()for arm in ['A','B'])
 gate['B_exact_common_roster_and_zero_gap']=all(d['selection']['arms']['B']['rosters_identical'] and all(p['paired_boundary']['corresponding_arc_gap_mm']['max']<=1e-6 for p in d['arms']['B']['held_pose'].values())for d in results.values())
 gate['A_actual_nonidentical_rosters_measurable_held_gap']=all(not d['selection']['arms']['A']['rosters_identical']and any(v['paired_boundary']['corresponding_arc_gap_mm']['max']>.25 for k,v in d['arms']['A']['held_pose'].items()if k!='rest')for d in results.values())
 gate['B_source_dense_seam_fidelity_noninferiority']=True;gate['B_side_objective_tradeoff']=True;gate['B_UV_and_weight_error_noninferiority']=True;gate['source_original_pose_equivalence_and_motion']=True
 for d in results.values():
  a=d['arms']['A'];b0=d['arms']['B']
  def rms(z):return np.array([v['same_source_dense_corresponding_arc_error_mm']['rms']for v in z['source_side_fidelity']])
  gate['B_source_dense_seam_fidelity_noninferiority'] &= all(rms(b0['held_pose'][k]).mean()<=rms(a['held_pose'][k]).mean()+.25 and np.all(rms(b0['held_pose'][k])<=rms(a['held_pose'][k])+.5)for k in a['held_pose'])
  ca=sum(x['side_total_objective_mm2']for x in d['selection']['arms']['A']['sides'].values());cb=sum(x['side_total_objective_mm2']for x in d['selection']['arms']['B']['sides'].values());gate['B_side_objective_tradeoff']&=cb<=1.25*ca or (cb-ca)/(2*(d['source_N']-d['retained_K_each']))<=.5
  gate['B_UV_and_weight_error_noninferiority']&=all(b0['source_rest_side_attributes'][str(i)]['UV_texel_approximation_error']['rms']<=a['source_rest_side_attributes'][str(i)]['UV_texel_approximation_error']['rms']+1 and b0['source_rest_side_attributes'][str(i)]['dense_weight_L1_approximation_error']['rms']<=a['source_rest_side_attributes'][str(i)]['dense_weight_L1_approximation_error']['rms']+.05 for i in [0,1])
  gate['source_original_pose_equivalence_and_motion']&=all(x['actual_native_original_gap_mm']['max']<=1e-6 for x in d['actual_native_poses'].values())and max(x['actual_source_movement_max_mm']for k,x in d['actual_native_poses'].items()if k!='rest')>=5
 r={'source_sha256':sha(SRC),'source_scope':'Actual CC0 Akane native shared UV seam boundary study. Exact source P/UV/J/W retained. B zero gap by construction; true diagnostic native posed skin, no complete retessellation or simulation.','source_qualification_original':json.load(open(D/'qualification.json')),'source_qualification_alternate':json.load(open(D/'alternate-qualification.json')),'source_only_alternate_screen':json.load(open(D/'alternate-source-only.json')),'targets':results,'B_scope_gates':{k:bool(v)for k,v in gate.items()},'passed_boundary_scope':all(gate.values()),'actual_evaluation_wall_seconds':time.monotonic()-st,'native_full_surface_generated':False,'new_model_fit_executed':False,'no_held_feedback':True}
 (D/'result.json').write_text(json.dumps(r,indent=2,default=lambda x:float(x)if isinstance(x,np.number)else bool(x)))
 for k,d in results.items():
  for pose in d['actual_native_poses']:
   a,b0=d['arms']['A']['held_pose'][pose],d['arms']['B']['held_pose'][pose]
   print(k,pose,'sourceMovementMax',d['actual_native_poses'][pose]['actual_source_movement_max_mm'],'A/B gap max',a['paired_boundary']['corresponding_arc_gap_mm']['max'],b0['paired_boundary']['corresponding_arc_gap_mm']['max'],'A/B source RMS sides',[[v['same_source_dense_corresponding_arc_error_mm']['rms']for v in p['source_side_fidelity']]for p in [a,b0]])
 print('gates',gate,flush=True)
if __name__=='__main__':main()
