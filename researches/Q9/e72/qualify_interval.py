"""Source-only e70 historical development data uncertainty width and candidate-independent feasibility; no new held acquisition or candidate."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;E=Path('${ANIMAKE_Q9_E70_ORIGINAL_STUDY}');C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(E));sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
from render_views import Camera
from scipy.spatial.transform import Rotation
SRC=C/'dist/pilot/anime-pilot-quad.glb';SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();CLIP='Idle_Glove';DEV=[.05,.2,.35,.5,.65,.8,.95];HELD=[.08,.16,.30,.40,.54,.68]
def unit(x):return x/np.linalg.norm(x)
def intervals(center,M,pix):
 """Exact trigonometric 2D pixel square intersections on [-pi,pi].
 Includes roots of each coordinate boundary plus seam; test midpoint each segment."""
 roots=[-np.pi,np.pi]
 for i in range(2):
    C=complex(M[i,0],M[i,1]);r=abs(C);ang=np.angle(C)
    if r<1e-12:continue
    for y in (pix[i]-.5,pix[i]+.5):
       z=(y-center[i])/r
       if abs(z)<=1+1e-12:
          a=np.arccos(np.clip(z,-1,1))
          roots.extend(((theta+np.pi)%(2*np.pi)-np.pi)for theta in (ang-a,ang+a))
 roots=np.unique(np.array(roots));out=[]
 for a,b in zip(roots,roots[1:]):
    t=(a+b)/2;p=center+M@np.array([np.cos(t),np.sin(t)])
    if (np.abs(p-pix)<=.5+1e-10).all():
       if out and abs(out[-1][1]-a)<1e-10:out[-1][1]=float(b)
       else:out.append([float(a),float(b)])
 # seam merge represented unwrapped interval centered around near -pi if applicable
 if len(out)>1 and abs(out[0][0]+np.pi)<1e-9 and abs(out[-1][-1]-np.pi)<1e-9:
    out=[[out[-1][0],out[0][1]+2*np.pi]]+out[1:-1]
 return out
def main():
 t=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede';ids={n.get('name'):i for i,n in enumerate(g.nodes)};cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640));rows=[]
 prior=json.loads((E/'source-qualification.json').read_text());assert prior['chosen_marker']['actual_raw_row']==30244;arm=[ids[x]for x in ['upperarm_l','lowerarm_l','hand_l']]
 for f in DEV:
    tm=f*g.clip_length(CLIP);w=g.world(moved=g._at_time(CLIP,tm));S,H=[w[k][:3,3]for k in (arm[0],arm[2])];axis=unit(H-S);p=g.parts(only=['Coat/0'],clip=CLIP,time=tm)[0].points[30244];center=S+axis*((p-S)@axis);rad=p-center;cross=np.cross(axis,rad)
    pixcenter=cam(center[None])[0,:2];M=np.column_stack(((cam((center+rad)[None])[0,:2]-pixcenter),(cam((center+cross)[None])[0,:2]-pixcenter)));xy=cam(p[None])[0,:2];pix=np.floor(xy)+.5;iv=intervals(pixcenter,M,pix);assert len(iv)==1 and iv[0][0]<=1e-10 and iv[0][1]>=-1e-10
    e=w[arm[1]][:3,3];re=np.linalg.norm((e-S)-axis*((e-S)@axis));width=iv[0][1]-iv[0][0]
    rows.append({'phase':f,'actual_source_marker_pixel_center':pix.tolist(),'true_source_projected_point_inside':bool((abs(xy-pix)<=.5).all()),'actual_feasible_single_interval_offset_deg':np.degrees(iv[0]).tolist(),'interval_width_deg':float(np.degrees(width)),'actual_historical_source_elbow_circle_radius_mm':float(re*1000),'maximum_elbow_chord_across_interval_mm':float(2*re*np.sin(width/2)*1000)})
 out={'scope':'historical source development only, actual source known material marker native source geometry and exact same camera; interval from exact continuous projected ellipse and same source observed pixel, not candidate selection; no held or candidate','source_sha256':SHA(SRC),'prior_e70_source_qualification_sha256':SHA(E/'source-qualification.json'),'new_fixed_held_phases_not_read':HELD,'rows':rows,'elapsed_s':time.monotonic()-t}
 (D/'source-interval-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
