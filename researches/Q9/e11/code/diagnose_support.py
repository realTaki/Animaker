"""Post-stop read-only diagnosis on original frozen TRAIN masks; no new acquisition/fit/held pose."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import C,sha,dump,project,ROOT
from design import read_train,control_centers,path_dir
from source_private import source_assets,actual_pose
def ray_crossings(P,F,p,v):
 Q=project(P,v,C['train_size']);xy=np.floor(project(p[None],v,C['train_size'])[0,:2]).astype(int)+.5;t=Q[F];e=t[:,1,:2]-t[:,0,:2];f=t[:,2,:2]-t[:,0,:2];den=e[:,0]*f[:,1]-e[:,1]*f[:,0];d=xy-t[:,0,:2];go=np.abs(den)>1e-12
 u=np.divide(d[:,0]*f[:,1]-d[:,1]*f[:,0],den,out=np.zeros(len(den)),where=go);w=np.divide(e[:,0]*d[:,1]-e[:,1]*d[:,0],den,out=np.zeros(len(den)),where=go)
 h=go&(u>=-1e-9)&(w>=-1e-9)&(1-u-w>=-1e-9)
 return [int(sum(h&(den<0))),int(sum(h&(den>0)))]
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--motion',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert (a.fit/'feasibility-fail.json').exists() and not (a.fit/'rest-freeze.json').exists() and not a.out.exists()
 a.out.mkdir()
 r,A,masks=read_train(a.train);centers=control_centers(A);S=source_assets(a.source,a.motion);P,F=actual_pose(S,{})
 data=json.loads((a.fit/'support.json').read_text())
 diag={'scope':'Post-qualification diagnosis only, original frozen training views and station centers, true isolated source ray–triangle witness used after stop; not a new fitting input or held evaluation. No candidate produced.','source_sha256':C['source_sha256'],'original_code_manifest_sha256':sha(ROOT/'code.sha256'),'original_training_manifest_sha256':sha(a.train/'manifest.json'),'original_support_sha256':sha(a.fit/'support.json'),'original_feasibility_fail_sha256':sha(a.fit/'feasibility-fail.json'),'branch_support':data,'actual_original_training_missing_origin_rays':{}}
 for k,Q in centers.items():
  dt=path_dir(Q);rows=[]
  for j,p in enumerate(Q):
   for v,m in zip(C['train_views'],masks):
    x,y=np.floor(project(p[None],v,C['train_size'])[0,:2]).astype(int);ok=0<=x<C['train_size'] and 0<=y<C['train_size'] and m[y,x]
    if not ok:
     b,c=np.deg2rad(v);near=np.array([np.sin(b)*np.cos(c),np.sin(c),np.cos(b)*np.cos(c)])
     rows.append({'station':j,'train_yaw_pitch':v,'foreground_dilated_origin':False,'actual_front_back_triangle_hits_at_origin_pixel':ray_crossings(P,F,p,v),'absolute_dot_view_station_axis':float(abs(dt[j]@near))})
  diag['actual_original_training_missing_origin_rays'][k]=rows
 U,inv=np.unique(S['P'],axis=0,return_inverse=True);FF=inv[F];E,N=np.unique(np.sort(np.vstack([FF[:,[0,1]],FF[:,[1,2]],FF[:,[2,0]]]),axis=1),axis=0,return_counts=True);verts=U[np.unique(E[N==1])];neck=verts[verts[:,1]>1.3]
 diag['actual_source_neck_cut_height_aggregate_mm_diagnostic_only']={'boundary_vertices':len(neck),'min':float(neck[:,1].min()*1000),'mean':float(neck[:,1].mean()*1000),'max':float(neck[:,1].max()*1000),'original_last_station_worldY':float(centers['torso'][-1,1]+S['frame']['origin_canonical_m'][1]*1000)}
 font=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',18);head=ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',25)
 board=Image.new('RGB',(1020,660),(27,34,44));d=ImageDraw.Draw(board)
 d.text((18,10),'Actual calibrated input support | Q9/e11 qualification stopped',font=head,fill='white')
 d.text((18,45),'Observed ray (teal) / missing support (orange) | eight directions per station',font=font,fill='white')
 d.text((18,72),'No fitted A/B candidate; no held geometry / animation comparison.',font=font,fill=(238,190,154))
 size=22
 for i,name in enumerate(['torso','arm.L','arm.R','leg.L','leg.R']):
  q=data[name];y=116+i*104;d.text((15,y),f"{name}: {q['rays']-q['missing']}/{q['rays']} support; min {q['minimum_station_support']}/8",font=font,fill='white')
  for j,row in enumerate(q['supports']):
   for h,ok in enumerate(row):
    x=15+j*96+h*(size//2);d.rectangle((x,y+34,x+9,y+61),fill=(72,171,157)if ok else (236,134,93))
   d.text((15+j*96,y+68),str(j),font=font,fill='white')
 d.text((18,638),'Qualification gate: at most 10% missing per branch, each station at least 6/8.',font=font,fill='white')
 board.save(a.out/'actual-support-diagnostic.jpg',quality=93)
 diag['candidate_or_held_evaluation_count']=0;diag['diagnostic_chart_sha256']=sha(a.out/'actual-support-diagnostic.jpg');dump(a.out/'diagnostic.json',diag)
 print('actual original qualification diagnostic',sha(a.out/'diagnostic.json'),flush=True)
if __name__=='__main__':main()
