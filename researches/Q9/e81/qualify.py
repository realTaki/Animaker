"""Actual source-only normalized wrist reach feasibility and semantic native frame qualification; no target candidate generation."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
D=Path(__file__).resolve().parent;C=Path('ANIMAKE_LOCAL_PATHS/e81/p003');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from scipy.spatial.transform import Rotation
S=C/'dist/pilot/anime-pilot-quad.glb';T=Path('ANIMAKE_LOCAL_PATHS/e81/p008');SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
SRC_CLIP='Idle_Glove';TARGET_CONTEXT='Step in place and return';DEV=[.05,.15,.25,.35,.50,.65,.80,.95];HELD=[.10,.20,.31,.47,.61,.72,.87]
def unit(a):
 n=np.linalg.norm(a);assert n>1e-9;return a/n
def proper(a):
 u,_,v=np.linalg.svd(a[:3,:3]);r=u@v;assert np.linalg.det(r)>0;return r
def frame(axis,reference):
 y=unit(axis);x=unit(reference-y*(reference@y));return np.column_stack((x,y,np.cross(x,y)))
def roll(M):return float(np.arctan2(M[0,2]-M[2,0],M[0,0]+M[2,2]))
class Role:
 def __init__(self,p,source):
    self.g=PosedGLB(p);self.is_source=source;self.N={x.get('name'):i for i,x in enumerate(self.g.nodes)};self.w=self.g.world()
    self.chest=self.N['spine_03'if source else 'chest'];self.neck=self.N['neck_01'if source else 'neck'];self.arm={}
    for s in ('l','r'):
       keys=[f'{k}_{s}'for k in ('upperarm','lowerarm','hand')]if source else [f'{k}.{s.upper()}'for k in ('upperarm','forearm','hand')]
       self.arm[s]=[self.N[k]for k in keys]
    x=unit(self.w[self.arm['l'][0]][:3,3]-self.w[self.arm['r'][0]][:3,3]);y0=self.w[self.neck][:3,3]-self.w[self.chest][:3,3];y=unit(y0-x*(x@y0));self.F=np.column_stack((x,y,np.cross(x,y)));assert np.linalg.det(self.F)>.999999;self.lengths={};self.L={};self.H={}
    for s,a in self.arm.items():
       self.lengths[s]=[float(np.linalg.norm(self.w[b][:3,3]-self.w[c][:3,3]))for c,b in zip(a,a[1:])]
       self.L[s]=[frame(np.asarray(self.g.nodes[b]['translation']),proper(self.w[c]).T@self.F[:,2])for c,b in zip(a,a[1:])]
       middle=self.N[f'middle_01_{s}'];index=self.N[f'index_01_{s}'];little=self.N[f'pinky_01_{s}']
       p0=self.w[a[-1]][:3,3];R=proper(self.w[a[-1]]);self.H[s]=frame(R.T@(self.w[middle][:3,3]-p0),R.T@(self.w[index][:3,3]-self.w[little][:3,3]))
 def pose_frame(self,w):return proper(w[self.chest])@proper(self.w[self.chest]).T@self.F
 def pose(self,clip,phase):
    return self.g.world(moved=self.g._at_time(clip,float(phase*self.g.clip_length(clip))))
def main():
 t=time.monotonic();assert SHA(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';assert SHA(T)=='5bd09bbdd1d6e5cc5be8ca4830c4b463ab2919d5b0ae74836f8359b6babd5476';s=Role(S,True);q=Role(T,False);rows=[]
 for ph in DEV:
    a=s.pose(SRC_CLIP,ph);b=q.pose(TARGET_CONTEXT,ph);M=q.pose_frame(b)@s.pose_frame(a).T;assert np.linalg.det(M)>.999;row={'phase':ph,'source_native_body_frame_det':float(np.linalg.det(M)),'arms':{}}
    for k in 'lr':
       aa,ee,hh=[a[i][:3,3]for i in s.arm[k]];ta=b[q.arm[k][0]][:3,3];u=unit(ee-aa);v=unit(hh-ee);axis=unit(hh-aa);pole=unit(ee-aa-axis*((ee-aa)@axis));normal=unit(np.cross(pole,axis));rs=[]
       for j,(i,L) in enumerate(zip(s.arm[k][:2],s.L[k])):
          F=frame((ee-aa)if j==0 else(hh-ee),normal);R=proper(a[i]);angle=roll(F.T@R@L);rec=F@Rotation.from_rotvec([0,angle,0]).as_matrix()@L.T;rs.append(float(Rotation.from_matrix(rec.T@R).magnitude()*180/np.pi))
       Ls=s.lengths[k];Lt=q.lengths[k];scale=sum(Lt)/sum(Ls);distance=float(np.linalg.norm(hh-aa)*scale);rad=(Lt[0]**2+distance**2-Lt[1]**2)/(2*distance)
       # Difference between engineered source-normalized task endpoint and segment-length transfer is analytical feasibility; no candidate geometry/pose rendered.
       baseline_expected_delta=np.linalg.norm((Lt[0]-scale*Ls[0])*u+(Lt[1]-scale*Ls[1])*v)*1000
       row['arms'][k]={'source_native_reach_fraction':float(np.linalg.norm(hh-aa)/sum(Ls)),'engineered_target_reach_mm':distance*1000,'target_circle_radius_mm':float(np.sqrt(max(0,Lt[0]**2-rad**2))*1000),'source_native_bend_plane_roll_decomp_error_deg':max(rs),'analytical_baseline_endpoint_defect_mm':float(baseline_expected_delta),'source_pose_segment_lengths_mm':[float(np.linalg.norm(ee-aa)*1000),float(np.linalg.norm(hh-ee)*1000)],'target_context_segment_lengths_mm':[float(np.linalg.norm(b[q.arm[k][1]][:3,3]-ta)*1000),float(np.linalg.norm(b[q.arm[k][2]][:3,3]-b[q.arm[k][1]][:3,3])*1000)]}
    rows.append(row)
 out={'scope':'actual source-only original Pilot source native normalized shoulder-relative wrist task into actual original Manju target native torso frame/known anatomy, engineered normalized target not actual author desired motion/contact; source original actual direction/roll/wrist orientation known; target original nonarm Step phase context, target fingers unchanged; no source contact or candidate geometry claimed','actual_source_sha256':SHA(S),'actual_target_sha256':SHA(T),'source_clip':SRC_CLIP,'source_clip_duration':s.g.clip_length(SRC_CLIP),'actual_target_context_clip':TARGET_CONTEXT,'actual_target_context_duration':q.g.clip_length(TARGET_CONTEXT),'source_native_arm_lengths_mm':{k:[x*1000 for x in v]for k,v in s.lengths.items()},'target_native_arm_lengths_mm':{k:[x*1000 for x in v]for k,v in q.lengths.items()},'actual_target_native_owners':len(list(q.g.surfaces())),'actual_target_native_existing_clips':len(q.g.doc['animations']),'source_dev_phases':DEV,'held_actual_pose_phases_unread':HELD,'rows':rows,'elapsed_s':time.monotonic()-t}
 (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
