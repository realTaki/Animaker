"""Actual source conditional ray admission, no held radial true value saved."""
import os,json,time
from pathlib import Path
import numpy as np
from source import SOURCES,native,direction_cells,actual_ray,select_maximin,dump,sha
D=Path(__file__).parent
def main():
    out={};shared={}
    for name in SOURCES:
        st=time.process_time();d=native(name);cells,num=direction_cells(d['H'],d['native_radius_m']);qual={a:[]for a in ('train','held')};counts={a:{'cell_count':0,'unique':0,'missing':0,'multiple':0}for a in qual}
        for row in cells:
            k=row['split'];counts[k]['cell_count']+=1;t=actual_ray(row['unit'],d['P'],d['F'])
            if len(t)==1:
                counts[k]['unique']+=1
                # Original measured training depths are permitted; no held native depth retained.
                z={**row}
                if k=='train':z['observed_native_head_radius_m']=float(t[0])
                qual[k].append(z)
            elif len(t)==0:counts[k]['missing']+=1
            else:counts[k]['multiple']+=1
        train=select_maximin(qual['train'],24)if len(qual['train'])>=24 else []
        u=np.array([z['unit']for z in train]);h=np.array([z['unit']for z in qual['held']])
        cond=None;rank=0;spread=[];near=None;fraction=None
        if len(u):
            q=u*u;rank=int(np.linalg.matrix_rank(q));cond=float(np.linalg.cond(q));spread=np.ptp(q,axis=0).tolist()
            if len(h):
                near=np.degrees(np.arccos(np.clip(np.max(h@u.T,axis=1),-1,1)))
                fraction=float(np.mean(near<=40.))
        g=[True,counts['train']['unique']>=24,counts['held']['unique']>=24 and counts['held']['unique']>=.35*counts['held']['cell_count'],bool(rank==3 and cond is not None and cond<=8 and min(spread)>=.25),bool(fraction is not None and fraction>=.8)]
        meta={k:d[k]for k in ('source_sha256','face_surface_T','hair_unique_exact_points','hair_root_group_count','native_radius_m','P_sha256','F_sha256','H_sha256')}
        out[name]={**meta,'input_near_head_actual_hair_point_count':num,'actual_angular_cell_admission':counts,'selected_train_count':len(train),'train_design_rank':rank,'train_design_condition':cond,'train_axis_squared_direction_spread':spread,'held_geometry_only_angular_support_fraction_40deg':fraction,'held_geometry_only_max_nearest_train_angle_degrees':float(np.max(near))if near is not None else None,'qualification_gates':g,'source_cpu_seconds':time.process_time()-st}
        print(name,counts,'rank',rank,'cond',cond,'spread',spread,'angular fraction',fraction,'gates',g,flush=True)
        # Keep true training measurements only. Held t not stored, held data carry actual direction/radius/IDs only.
        if train:shared[name]={'train_unit':u,'train_native_radius_m':np.array([r['observed_native_head_radius_m']for r in train]),'train_cell':np.array([r['cell']for r in train],int),'held_unit':h,'held_hair_radius_m':np.array([r['hair_radius_m']for r in qual['held']]),'held_cell':np.array([r['cell']for r in qual['held']],int).reshape(-1,2),'held_native_hair_point_id':np.array([r['source_hair_point_index']for r in qual['held']],int),'original_collider_radius_m':np.array(d['native_radius_m'])}
    passing=all(all(z['qualification_gates'])for z in out.values())
    if passing:
        for name,arr in shared.items():
            p=D/'private'/f'{name}-common.npz';np.savez_compressed(p,**arr);out[name]['common_input_sha256']=sha(p)
    dump(D/'qualification.json',{'scope':'Source-only actual positive ray unique support count. Held ray t values NOT persisted or sent to candidate; source geometry used for qualification count, true labels only evaluator after prediction freeze.','sources':out,'all_gates_pass':passing,'prediction_performed':False})
if __name__=='__main__':main()
