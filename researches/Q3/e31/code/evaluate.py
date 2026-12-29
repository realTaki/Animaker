"""Independent actual native source validation, not part of any iterative fit."""
from pathlib import Path
import json,hashlib,sys,time
from collections import Counter
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from render_views import Camera,raster,clay
from strict_crossing_gate import exact
from surface_metrics import strict,geometry_top,surface600
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
YAW=[(22.5,9),(292.5,-9),(337.5,16),(157.5,-13),(247.5,11),(67.5,-16)]
def boundary(mask):return mask&~binary_erosion(mask,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],bool),border_value=0)
def iou(a,b):return float((a&b).sum()/max((a|b).sum(),1))
def cont(a,b):
 ba=boundary(a);bb=boundary(b);d=np.r_[distance_transform_edt(~bb)[ba],distance_transform_edt(~ba)[bb]];return {'mean':float(d.mean()),'p95':float(np.percentile(d,95))}
def contacts(P,F,Q,G,C,names):
 pairs=strict(P,F,Q,G);c=Counter(names[C[j]-1]for j in pairs[:,1]) if len(pairs)else Counter()
 return {'count':len(pairs),'category_counts':dict(c),'categories':sorted(c)},pairs
def camera_data(P,F,Q,G,c):
 h,_,de=raster(c(P),F,c.size,False);hc,_,dc=raster(c(Q),G,c.size,False);iso=h>=0;vis=iso&(de>dc+1e-8);return (h,iso,vis,hc,dc)
def view_result(P,F,c,source):
 h,_,d=raster(c(P),F,c.size,False);a=h>=0;vis=a&(d>source[4]+1e-8);siso=source[1];svis=source[2]
 return {'yaw_pitch':[c.yaw,c.pitch],'held_isolated_IoU':iou(a,siso),'held_visible_with_context_IoU':iou(vis,svis),'contour_px':cont(a,siso),'isolated_pixels':int(a.sum()),'visible_target_pixels':int(vis.sum())}
def wire(P,F,c,im,h):
 # Edge projection; source/candidate actual geometry. Hidden line approximate visible-face edge only, not a formal render metric.
 out=Image.fromarray(im.copy());dr=ImageDraw.Draw(out);v=c(P);ids=np.unique(h[h>=0])
 es=np.unique(np.sort(np.stack([F[ids][:,[0,1]],F[ids][:,[1,2]],F[ids][:,[2,0]]],1).reshape(-1,2),axis=1),axis=0)
 for a,b in es:dr.line((v[a,0],v[a,1],v[b,0],v[b,1]),fill='#41515d',width=1)
 return out
def main():
 begin=time.monotonic();assert json.load(open(D/'initial-qualification.json'))['status']=='PASS';results={};HOLD=D/'held-private';HOLD.mkdir(exist_ok=True);board=Image.new('RGB',(4*350,4*350+85),(243,240,234));draw=ImageDraw.Draw(board);ft=lambda n:ImageFont.load_default(size=n)
 draw.text((12,7),'Actual private native Akari-Kira | iterative mesh vs mathematical controls',font=ft(23),fill='#243849');draw.text((12,41),'Actual same camera: source truth / common initial / A12 free vertex / B12 numeric affine controls. No art approval.',font=ft(15),fill='#243849')
 for j,z in enumerate(['actual source','initial state','A twelve iterations','B twelve iterations']):draw.text((350*j+8,66),z,fill='#243849',font=ft(14))
 for k in [9,13]:
  ix=0 if k==9 else 1;packet=json.load(open(D/f'observed/id{k}/packet.json'));z=np.load(D/f'evaluator-private/id{k}/native-and-context.npz');P,F=z['P'],z['F'];Q,G,C,names=z['context_P'],z['context_F'],z['context_label'],z['context_names'];cam0=packet['camera'][0];center=np.asarray(cam0['target_m']);span=cam0['picture_height_m'];cams=[Camera(center,span,y,e,size=(512,512))for y,e in YAW]
  source=[camera_data(P,F,Q,G,c)for c in cams]
  s0,sp=contacts(P,F,Q,G,C,names);np.savez_compressed(HOLD/f'id{k}-native-contact-pairs.npz',pairs=sp)
  for i,src in enumerate(source):
   Image.fromarray(src[1].astype('u1')*255).save(HOLD/f'id{k}-source-held{i}-isolated.png');Image.fromarray(src[2].astype('u1')*255).save(HOLD/f'id{k}-source-held{i}-visible.png')
  data={'target':k,'native_source_contact':s0,'native_truth_T':len(F),'native_truth_own_crossing':len(exact(P,F,np.ones(len(F),bool))),'source_observed_length_mm':float(abs(packet['point_observations'][0]['relative_y_mm']-packet['point_observations'][-1]['relative_y_mm'])),'arms':{},'held_camera':YAW}
  cache={};selected={}
  for arm in ['A','B']:
   rc=json.load(open(D/f'candidate-private/id{k}-{arm}-receipt.json'));p=D/f'candidate-private/id{k}-{arm}-states.npz';assert sha(p)==rc['state_sha256'];aa=np.load(p);I=aa['F'];assert len(I)==256;old=aa['selected_states'];assert len(old)==13 and len(aa['proposed_states'])==12
   states=[]
   for j,rel in enumerate(old):
    sh=hashlib.sha256(rel.tobytes()).hexdigest();assert sh==rc['selected_states'][j]['selected_state_exact_sha256'];world=center+rel/1000
    if sh not in cache:
     start=time.monotonic();views=[view_result(world,I,c,v)for c,v in zip(cams,source)];surf=surface600((P,F),(world,I),28262+k);con,pairs=contacts(world,I,Q,G,C,names);new=sorted(set(con['categories'])-set(s0['categories']));co=con|{'new_categories_vs_native':new};top=geometry_top(world,I);own=len(exact(world,I,np.ones(len(I),bool)));res={'held_views':views,'held_mean_isolated_IoU':float(np.mean([x['held_isolated_IoU']for x in views])),'held_mean_visible_IoU':float(np.mean([x['held_visible_with_context_IoU']for x in views])),'held_mean_contour_px':float(np.mean([x['contour_px']['mean']for x in views])),'actual_true_surface':surf,'native_strict_cross':co,'actual_own_strict_cross':own,'topology':top,'held_evaluation_seconds':time.monotonic()-start,'exact_state_sha256':sh};cache[sh]=(res,pairs);np.savez_compressed(HOLD/f'id{k}-{arm}-round{j:02d}-contact.npz',pairs=pairs)
    else:res,pairs=cache[sh]
    states.append({'round':j,**res})
    print(k,arm,j,'held',res['held_mean_isolated_IoU'],'trueRMS',surf['bidirectional_RMS_mm']if False else res['actual_true_surface']['bidirectional_RMS_mm'],'cross',res['native_strict_cross']['count'],flush=True)
   data['arms'][arm]={'editable_parameters':rc['editable_parameters'],'proposals':rc['proposal_count'],'accepted_count':rc['accepted_count'],'actual_iteration_wall_seconds':rc['iteration_wall_seconds'],'observed_iteration_receipt':rc,'independent_held_states':states};selected[arm]=center+old[-1]/1000
  initial=center+np.load(D/f'candidate-private/id{k}-initial.npz')['P0']/1000;I=np.load(D/f'candidate-private/id{k}-initial.npz')['F'];data['initial_shared_exact_P_I']=True
  # actual fixed camera source and candidate source-fixed context silhouette and visible clay, plus native wire.
  for ri,ci in enumerate([0,1]):
   c=cams[ci];z0=source[ci];base=clay(Q,G,z0[3],c)
   for j,(p0,f0)in enumerate([(P,F),(initial,I),(selected['A'],I),(selected['B'],I)]):
    h,_,de=raster(c(p0),f0,c.size,False);vs=(h>=0)&(de>z0[4]+1e-8);clr=clay(p0,f0,h,c);im=base.copy();im[vs]=clr[vs]*.3+np.array([66,173,214])*.7
    board.paste(Image.fromarray(im).resize((350,350)),(j*350,85+(ix*2+ri)*350));draw.text((j*350+8,85+(ix*2+ri)*350+7),f'ID{k} yaw{c.yaw} pitch{c.pitch}',fill='#243849',font=ft(14))
    if ci==0:wire(p0,f0,c,clr,h).save(HOLD/f'id{k}-part{j}-held-wire.png')
  results[str(k)]=data
 board.save(D/'private-held-context-board.jpg',quality=91)
 # separately render actual isolated source and candidates for shape comparison, not context concealment.
 ib=Image.new('RGB',(4*350,4*350+60),(243,240,234));dr=ImageDraw.Draw(ib);dr.text((8,6),'Actual native source / initial / A12 / B12 isolated held clay',font=ft(21),fill='#223749')
 for ix,k in enumerate([9,13]):
  z=np.load(D/f'evaluator-private/id{k}/native-and-context.npz');P,F=z['P'],z['F'];pk=json.load(open(D/f'observed/id{k}/packet.json'));cx=np.asarray(pk['camera'][0]['target_m']);sp=pk['camera'][0]['picture_height_m'];w=np.load(D/f'candidate-private/id{k}-initial.npz');I=w['F'];A=np.load(D/f'candidate-private/id{k}-A-states.npz')['selected_states'][-1];B=np.load(D/f'candidate-private/id{k}-B-states.npz')['selected_states'][-1]
  for ri,ci in enumerate([0,3]):
   yaw,pit=YAW[ci];c=Camera(cx,sp,yaw,pit,size=(512,512))
   for j,(p0,f0)in enumerate([(P,F),(cx+w['P0']/1000,I),(cx+A/1000,I),(cx+B/1000,I)]):
    h,_,_=raster(c(p0),f0,c.size,False);im=clay(p0,f0,h,c);ib.paste(Image.fromarray(im).resize((350,350)),(350*j,60+350*(ix*2+ri)));dr.text((j*350+9,60+350*(ix*2+ri)+7),f'ID{k} yaw{yaw} pitch{pit}',font=ft(14),fill='#223749')
 ib.save(D/'private-held-isolated-board.jpg',quality=92)
 def finals(d,arm):return d['arms'][arm]['independent_held_states'][-1]
 def train(d,arm):return d['arms'][arm]['observed_iteration_receipt']['selected_states']
 # Same initial state proof and actual primary gates on final state, no best-checkpoint selection.
 gates={};gates['same_budget_and_guard']=all(all(d['arms'][a]['proposals']==12 and all(z['actual_own_strict_cross']==0 and z['topology']['T']==256 and z['topology']['V']==130 for z in d['arms'][a]['independent_held_states'])for a in ['A','B'])for d in results.values())
 gates['both_controls_and_free_vertices_improve_10pct']=all(all(train(d,a)[-1]['support_RMS_mm']<=.9*train(d,a)[0]['support_RMS_mm']for a in ['A','B'])for d in results.values())
 gates['held_isolated_IoU_noninferiority']=np.mean([finals(d,'B')['held_mean_isolated_IoU']for d in results.values()])>=np.mean([finals(d,'A')['held_mean_isolated_IoU']for d in results.values()])-.01 and all(finals(d,'B')['held_mean_isolated_IoU']>=finals(d,'A')['held_mean_isolated_IoU']-.025 for d in results.values())
 gates['true_surface_RMS_noninferiority']=np.mean([finals(d,'B')['actual_true_surface']['bidirectional_RMS_mm']for d in results.values()])<=np.mean([finals(d,'A')['actual_true_surface']['bidirectional_RMS_mm']for d in results.values()])+.5 and all(finals(d,'B')['actual_true_surface']['bidirectional_RMS_mm']<=finals(d,'A')['actual_true_surface']['bidirectional_RMS_mm']+1 for d in results.values())
 gates['no_more_contact_vs_A']=all(set(finals(d,'B')['native_strict_cross']['categories'])<=set(finals(d,'A')['native_strict_cross']['categories']) and finals(d,'B')['native_strict_cross']['count']<=finals(d,'A')['native_strict_cross']['count']for d in results.values())
 gates['observed_residual_noninferiority']=all(train(d,'B')[-1]['support_RMS_mm']<=train(d,'A')[-1]['support_RMS_mm']+.5 for d in results.values())
 gates['measured_iteration_wall_noninferiority']=sum(d['arms']['B']['actual_iteration_wall_seconds']for d in results.values())<=2*sum(d['arms']['A']['actual_iteration_wall_seconds']for d in results.values())
 absolute={}
 for k,d in results.items():
  z=finals(d,'B');absolute[k]={'held_IoU':z['held_mean_isolated_IoU']>=.9,'true_RMS':z['actual_true_surface']['bidirectional_RMS_mm']<=.03*d['source_observed_length_mm'],'no_new_source_contact':not z['native_strict_cross']['new_categories_vs_native'],'strict_total_le_source':z['native_strict_cross']['count']<=d['native_source_contact']['count'],'zero_own':z['actual_own_strict_cross']==0}
 result={'source_sha256':'a1e886307bcaa2753e0e2377eb06c7eeedf47a01a2d4198b25a098695e69c27c','qualification':json.load(open(D/'qualification.json')),'initial_qualification':json.load(open(D/'initial-qualification.json')),'targets':results,'comparative_gates':{k:bool(v)for k,v in gates.items()},'comparative_pass':all(gates.values()),'absolute_B':{k:{h:bool(v)for h,v in q.items()}for k,q in absolute.items()},'absolute_B_pass':all(all(x.values())for x in absolute.values()),'actual_eval_wall_seconds':time.monotonic()-begin,'no_held_feedback':True}
 (D/'result.json').write_text(json.dumps(result,indent=2))
 print('gates',gates,'absolute',absolute,flush=True)
if __name__=='__main__':main()
