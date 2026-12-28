"""Read-only post-stop examination of remaining V2 shoulder-near torso station. No reraster or fit."""
import argparse,json
from pathlib import Path
import numpy as np
from common import C,ROOT,project,unit,sha,dump
from fit_v2 import read_train_v2,centers_for_neck
from design import path_dir,frame_from_dir
def main():
 p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 assert not a.out.exists() and (a.fit/'feasibility-fail.json').exists()and not(a.fit/'rest-freeze.json').exists()
 _,A,masks=read_train_v2(a.train);d=json.loads((a.fit/'support.json').read_text());off=d['neck_endpoint_search']['selected_offset_mm']
 axis=unit(A['head']-A['neck']);top=A['head']+.25*(A['head']-A['neck'])-off*axis
 P=centers_for_neck(A,top);i=6;t=path_dir(P)[i];p=P[i];f,s,_=frame_from_dir(t);rad=np.arange(251)
 rows=[]
 for j,ang in enumerate(np.linspace(0,2*np.pi,8,endpoint=False)):
  q=p+rad[:,None]*(np.cos(ang)*f+np.sin(ang)*s);O=[];exits=[]
  for k,v in enumerate(C['train_views']):
   xy=np.floor(project(q,v,C['train_size'])[:,:2]).astype(int);good=(xy>=0).all(1)&(xy<C['train_size']).all(1);z=np.zeros(len(q),bool);z[good]=masks[k][xy[good,1],xy[good,0]];O.append(z);ii=np.flatnonzero(~z);exits.append(int(ii[0])if len(ii)else None)
  oo=np.all(O,0);ii=np.flatnonzero(~oo);valid=bool(oo[0]and len(ii)and ii[0]>=2);assert valid==d['torso']['supports'][i][j]
  rows.append({'radial_direction_index':j,'intersection_first_exit_mm':int(ii[0])if len(ii)else None,'each_original_train_view_first_exit_mm':exits,'qualified':valid})
 dump(a.out,{'scope':'Exact V2 remaining support failure, original frozen six horizontal torso masks only, no new source acquisition/fit/pose. Null denotes foreground remains all the way through predeclared 250mm support range. Diagnostic uses known rig landmarks only, no donor source P/I.','v2_support_sha256':sha(a.fit/'support.json'),'station':'torso 6','source_relative_to_known_shoulder_joint_height_mm':float(p[1]-np.mean([A['leftUpperArm'][1],A['rightUpperArm'][1]])),'torso_control_fraction':C['torso_control_t'][i],'station_ray_first_exits':rows,'interpretation':'Three rays rejected because existing side views exit at 1mm, two because the union silhouette never exits through 250mm in ANY original view; three valid rays. Near-shoulder branch overlap and axial openings still obstruct common-body section inference. No new repair or topology verdict.'})
 print(sha(a.out))
if __name__=='__main__':main()
