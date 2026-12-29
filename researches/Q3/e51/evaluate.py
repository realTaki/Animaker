"""After actual predictions freeze only: native source held W, original actual posed points, raw strict source contacts and opaque geometry owner visibility."""
from pathlib import Path
import os,json,time,subprocess
import numpy as np
from PIL import Image,ImageDraw
from posed_glb import PosedGLB
from render_views import Camera,raster,clay
from strict_crossing_gate import exact
from native_profiles import SOURCES,rings,sha,dump
from skin_ops import raw_map,chart_geometry,selected_weights,pose_world,POSES,LBS
from predict import FILES
D=Path(__file__).parent;ROOT=Path(os.environ['ANIMAKE_NATIVE_SOURCE_ROOT']);NAME='Miry-imagine-anime';CAMERAS=((15,5),(135,-10),(255,10))
def metrics(x):
 a=np.asarray(x,float);assert a.size>0 and np.isfinite(a).all()
 return {'mean':float(a.mean()),'RMS':float(np.sqrt(np.mean(a*a))),'p95':float(np.quantile(a,.95)),'max':float(a.max()),'count':int(a.size)}
def scene(m,turn,data,g,r):
 parts=m.parts(turn=turn);P=[];F=[];c=[];off=0;foff=0;ix={};fi={}
 for p in parts:
    ix[p.name]=off;fi[p.name]=foff;P.append(p.points);F.append(p.triangles+off);c.append(np.full(len(p.triangles),not p.two_sided,bool));off+=len(p.points);foff+=len(p.triangles)
 P,F,c=np.vstack(P),np.vstack(F),np.r_[tuple(c)];sel=np.zeros(len(F),bool);hf=0
 for raw in data['raw']:
    nf=len(raw['triangles']);nm=raw['prim'];local=np.flatnonzero(data['face_owners'][hf:hf+nf]==r['owner']);sel[fi[nm]+local]=True
    # Native source original triangle id mapping exact.
    orig=np.asarray(raw['raw_ids'])[raw['triangles']-raw['offset']]
    assert np.array_equal(F[fi[nm]:fi[nm]+nf]-ix[nm],orig)
    hf+=nf
 assert sel.sum()==r['T'] and hf==len(data['face_owners'])
 groups=[]
 for v in g['physical'].ravel():
    groups.append(np.array([ix[nm]+i for _,i,nm,_ in g['lookup'][int(v)]],int))
 one=np.array([a[0] for a in groups]);ref=P[one].reshape((*g['physical'].shape,3));dup=max(float(np.max(np.linalg.norm(P[a]-P[a[0]],axis=1)))for a in groups)*1000
 return P,F,c,sel,groups,ref,dup
def modify(P,groups,estimate,dr,shape):
 out=P.copy();held=np.ones(shape[0],bool);held[dr]=False
 flat=np.repeat(held,shape[1]);pred=estimate.reshape(-1,3);changed=[]
 for i,a in enumerate(groups):
    if flat[i]:out[a]=pred[i];changed.extend(a.tolist())
 keep=np.ones(len(P),bool);keep[changed]=False
 assert np.array_equal(out[keep],P[keep])
 return out
def render(P,F,c,sel,cam):
 xyz=cam(P);hit,_,_=raster(xyz,F,cam.size,c);mask=(hit>=0)&sel[np.maximum(hit,0)]
 return xyz,hit,mask
def run():
 subprocess.run(['sha256sum','-c','prediction-freeze.sha256'],cwd=D,check=True)
 q=json.loads((D/'original-donor-qualification.json').read_text());qualified=[z for z in q['sources'][NAME]['rows']if z['qualified']];assert set(str(z['owner'])for z in qualified)==set(FILES)
 pred={mode:json.loads((D/f'candidate-{mode}.json').read_text())for mode in 'AB'}
 base,_,data=rings(ROOT,NAME);refs,surf=raw_map(data);source_rows={z['owner']:z for z in base};m=data['m'];path=ROOT/SOURCES[NAME][0];assert sha(path)==SOURCES[NAME][1];native=PosedGLB(path)
 results=[];raw={};contacts={};masks={};tstart=time.process_time()
 for qrow in qualified:
    k=str(qrow['owner']);p=D/'private'/f'{NAME}-{k}-common.npz';assert sha(p)==FILES[k]==qrow['private_common_sha256'];z=np.load(p)
    r=source_rows[int(k)];g=chart_geometry(data,r,refs,surf);dr=z['donor_rows'];physical=z['physical'];assert np.array_equal(physical,g['physical'])and np.array_equal(dr,g['donor_rows'])and np.array_equal(z['joints'],g['joints'])and np.array_equal(z['ibm'],g['ibm'])and np.array_equal(z['native_local_P'],g['native_local_P'])
    keep=np.ones(len(physical),bool);keep[dr]=False;hidden=physical[keep];trueh,err,reads=selected_weights(data,g,hidden,surf);true=np.zeros((len(physical),4,len(z['joints'])));true[dr]=z['donor_W'];true[keep]=trueh
    assert np.allclose(true.sum(2),1,rtol=0,atol=1e-12)
    ww={};res={'native_owner':int(k),'actual_rows':len(physical),'actual_T':r['T'],'held_points':int(hidden.size),'actual_held_source_W_raw_reads':reads,'actual_held_duplicate_W_L1_max':err,'actual_true_full_section_mean_longitudinal_variation_L1':float(np.sum(abs(np.diff(np.mean(true,axis=1),axis=0)))),'actual_true_held_section_mean_longitudinal_variation_L1':float(np.sum(abs(np.diff(np.mean(trueh,axis=1),axis=0)))),'actual_source_held_positive_joint_count':int(np.sum(np.any(trueh>1e-7,axis=(0,1)))),'actual_observed_donor_joint_count':int(np.sum(np.any(z['donor_W']>1e-7,axis=(0,1)))),'arms':{},'poses':[]}
    observed=np.any(z['donor_W']>0,axis=(0,1));res['actual_held_mean_unobserved_joint_mass']=float(trueh[...,~observed].sum(axis=-1).mean())
    for mode in 'AB':
        pk=D/'private'/f'{k}-pred-{mode}.npz';assert sha(pk)==pred[mode][k]['prediction_sha256'];a=np.load(pk)['W'];assert a.shape==true.shape and np.array_equal(a[dr],z['donor_W'])and np.min(a)>=0 and np.allclose(a.sum(2),1,rtol=0,atol=1e-12)and not np.any(a[...,~observed]>1e-12);ww[mode]=a
        werr=np.sum(abs(a[keep]-trueh),axis=-1);raw[f'{k}_{mode}_W_L1']=werr;res['arms'][mode]={'held_W_L1':metrics(werr)}
    raw[f'{k}_actual_held_W']=trueh
    neutral=z['native_neutral_P'];center=(neutral.reshape(-1,3).max(0)+neutral.reshape(-1,3).min(0))/2;span=1.25*np.linalg.norm(np.ptp(neutral.reshape(-1,3),axis=0));assert span>0
    j=int(z['diagnostic_joint'])
    for tag,ax,deg in POSES:
        world,turn=pose_world(m,j,ax,deg);p0,F,c,sel,groups,truth,dup=scene(native,turn,data,g,r)
        manual=LBS(z['native_local_P'],true,z['joints'],z['ibm'],world)
        manual_delta=float(np.max(np.linalg.norm(manual-truth,axis=-1))*1000)
        truthmotion=np.linalg.norm(truth[keep]-neutral[keep],axis=-1)*1000
        raw[f'{k}_{tag}_true_held_pose']=truth[keep];raw[f'{k}_{tag}_true_held_motion']=truthmotion
        P={'source':p0};rr={'pose':tag,'actual_native_source_duplicate_pose_max_mm':dup,'actual_true_source_LBS_max_readback_delta_mm':manual_delta,'actual_source_held_motion_mm':metrics(truthmotion),'arms':{},'views':[]}
        for mode in 'AB':
            estimate=LBS(z['native_local_P'],ww[mode],z['joints'],z['ibm'],world)
            de=np.linalg.norm(estimate[keep]-truth[keep],axis=-1)*1000;raw[f'{k}_{tag}_{mode}_P_error']=de;raw[f'{k}_{tag}_{mode}_P']=estimate[keep]
            P[mode]=modify(p0,groups,estimate,dr,physical.shape);rr['arms'][mode]={'held_actual_native_position_error_mm':metrics(de)}
        cp={}
        for mode in ('source','A','B'):
            v=exact(P[mode],F,sel);contacts[f'{k}_{tag}_{mode}']=v;cp[mode]=set(map(tuple,v.tolist()))
        rr['actual_source_raw_strict_incident_pairs']=len(cp['source'])
        for mode in 'AB':
            rr['arms'][mode]['raw_strict_incident_pairs']=len(cp[mode]);rr['arms'][mode]['novel_vs_actual_source_raw_pair_ids']=len(cp[mode]-cp['source']);rr['arms'][mode]['lost_vs_actual_source_raw_pair_ids']=len(cp['source']-cp[mode])
        for i,(yaw,pitch)in enumerate(CAMERAS):
            cam=Camera(center,span,yaw,pitch,size=(384,384));draw={mode:render(v,F,c,sel,cam)for mode,v in P.items()}
            source_mask=draw['source'][2];support=int(source_mask.sum());view={'camera_yaw_pitch':[yaw,pitch],'actual_native_source_visible_pixels':support,'qualified':support>=16,'arms':{}}
            for mode in ('source','A','B'):
                ms=draw[mode][2];masks[f'{k}_{tag}_{i}_{mode}']=ms
                if mode=='source':continue
                union=int(np.sum(ms|source_mask));inter=int(np.sum(ms&source_mask));view['arms'][mode]={'actual_visible_pixels':int(ms.sum()),'union':union,'intersection':inter,'IoU':inter/union if support>=16 and union else None}
            rr['views'].append(view)
            if i==0:
                board=Image.new('RGB',(3*384,384+30),'white');drw=ImageDraw.Draw(board)
                for a,mode in enumerate(('source','A','B')):
                    xyz,hit,ms=draw[mode];im=clay(P[mode],F,hit,cam);im[ms]=np.rint(im[ms].astype(float)*.5+np.array([160,75,135])*.5).astype('u1');board.paste(Image.fromarray(im),(a*384,30));drw.text((a*384+10,9),mode+' native geometry',fill='black')
                board.save(D/'private'/f'{k}-{tag}-actual-opaque.jpg',quality=90)
        res['poses'].append(rr)
        print(k,tag,'actual W',res['arms']['A']['held_W_L1']['mean'],res['arms']['B']['held_W_L1']['mean'],'actual P',rr['arms']['A']['held_actual_native_position_error_mm']['RMS'],rr['arms']['B']['held_actual_native_position_error_mm']['RMS'],'actual novel',rr['arms']['A']['novel_vs_actual_source_raw_pair_ids'],rr['arms']['B']['novel_vs_actual_source_raw_pair_ids'],'source visible',[x['actual_native_source_visible_pixels']for x in rr['views']],flush=True)
    results.append(res)
 np.savez_compressed(D/'private'/'held-native-point-arrays.npz',**raw)
 np.savez_compressed(D/'private'/'actual-raw-strict-pairs.npz',**contacts)
 np.savez_compressed(D/'private'/'actual-visible-masks.npz',**masks)
 macro={}
 for mode in 'AB':
    w=np.mean([r['arms'][mode]['held_W_L1']['mean']for r in results]);p=np.mean([z['arms'][mode]['held_actual_native_position_error_mm']['RMS']for r in results for z in r['poses']]);views=[v['arms'][mode]['IoU']for r in results for z in r['poses']for v in z['views']if v['qualified']]
    macro[mode]={'held_W_L1_equal_owner_mean':float(w),'actual_held_P_RMS_equal_pose_owner_mm':float(p),'opaque_visible_IoU_mean':float(np.mean(views))if views else None,'qualified_visibility_views':len(views),'novel_strict_raw_pair_occurrences':sum(z['arms'][mode]['novel_vs_actual_source_raw_pair_ids']for r in results for z in r['poses']),'actual_strict_pair_occurrences':sum(z['arms'][mode]['raw_strict_incident_pairs']for r in results for z in r['poses'])}
 A,B=macro['A'],macro['B'];wa,wb=A['held_W_L1_equal_owner_mean'],B['held_W_L1_equal_owner_mean'];pa,pb=A['actual_held_P_RMS_equal_pose_owner_mm'],B['actual_held_P_RMS_equal_pose_owner_mm']
 motion=float(np.mean([v['actual_source_held_motion_mm']['RMS']for r in results for v in r['poses']]));vary=float(np.mean([r['actual_true_held_section_mean_longitudinal_variation_L1']for r in results]))
 gates=[all(r['actual_held_duplicate_W_L1_max']<=1e-6 and all(z['actual_native_source_duplicate_pose_max_mm']<=.001 and z['actual_true_source_LBS_max_readback_delta_mm']<=.001 for z in r['poses'])for r in results),len(results)==3 and sum(r['held_points']for r in results)==548 and vary>=.20 and motion>=1.,wa-wb>=.025 and (wa-wb)/wa>=.15 if wa>0 else False,pa-pb>=.25 and (pa-pb)/pa>=.15 if pa>0 else False,wb<=wa+max(.005,.05*wa)and pb<=pa+max(.05,.05*pa),B['novel_strict_raw_pair_occurrences']==0,A['opaque_visible_IoU_mean']is not None and B['opaque_visible_IoU_mean']>=A['opaque_visible_IoU_mean']-.01 and all(any(v['qualified']for v in z['views'])for r in results for z in r['poses'])]
 out={'scope':'Separate Miry-only observed donor-qualified source chart W and original actual diagnostic pose/opaque source geometry comparison; no captured motion, source file update, stock style or physics guarantee','prediction_freeze_sha256':sha(D/'prediction-freeze.sha256'),'actual_source_sha256':SOURCES[NAME][1],'actual_chart_rows':results,'equal_owner_macro':macro,'true_actual_held_motion_macro_RMS_mm':motion,'true_actual_source_longitudinal_variation_macro_L1':vary,'actual_source_strict_incident_pair_occurrences':sum(z['actual_source_raw_strict_incident_pairs']for r in results for z in r['poses']),'candidate_scoring_and_IBMs_relation':'Actual native original source rig and unchanged geometry; native donor and other scene positions unchanged in actual evaluation; local W estimates only','evaluation_CPU_seconds':time.process_time()-tstart,'private_point_arrays_sha256':sha(D/'private'/'held-native-point-arrays.npz'),'private_exact_contact_ids_sha256':sha(D/'private'/'actual-raw-strict-pairs.npz'),'private_visible_masks_sha256':sha(D/'private'/'actual-visible-masks.npz'),'gates_prelocked':gates,'strict_pass':all(gates)}
 dump(D/'result.json',out);print('macro',macro,'true motion',motion,'true W variation',vary,'gate',gates,flush=True)
if __name__=='__main__':run()
