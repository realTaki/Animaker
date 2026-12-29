"""Source+target task definition. Exact native authored source keys and actual target
nonarm context are inputs. No target author attempted motion/contact truth exists."""
from qualify import *
from scipy.spatial.transform import Rotation as R
NEW_CLIP='e81_normalized_wrist_reach'
MID_IDX=[21,43,66,101,131,155]
def held_roster(keys,duration):
    return [{'label':f'mid_{i}_{i+1}','time':float((keys[i]+keys[i+1])*.5),'source_input_phase':float((keys[i]+keys[i+1])*.5/duration),'source_input_bracket':[i,i+1]}for i in MID_IDX]+[{'label':'fractional_source_hold','time':float(.87*duration),'source_input_phase':.87,'source_input_bracket':[180,181]}]
def task(s,q,tm):
    L=s.g.clip_length(SRC_CLIP);ph=tm/L
    a=s.g.world(moved=s.g._at_time(SRC_CLIP,tm));b=q.pose(TARGET_CONTEXT,ph)
    M=q.pose_frame(b)@s.pose_frame(a).T
    out={}
    for k in 'lr':
        p,e,h=[a[i][:3,3]for i in s.arm[k]]
        u,v,axis=unit(e-p),unit(h-e),unit(h-p)
        pole=unit(e-p-axis*((e-p)@axis));normal=unit(np.cross(pole,axis))
        target_p=b[q.arm[k][0]][:3,3];Ls=s.lengths[k];Lt=q.lengths[k]
        target_vec=M@(h-p)*(sum(Lt)/sum(Ls));goal=target_p+target_vec
        r=[]
        for d,i,F in zip((u,v),s.arm[k][:2],s.L[k]):
            r.append(roll(frame(d,normal).T@proper(a[i])@F))
        out[k]={'S':target_p,'goal':goal,'axis':M@axis,'pole':M@pole,'normal':M@normal,'U':M@u,'V':M@v,
                'roll':r,'handworld':M@proper(a[s.arm[k][-1]])@s.H[k]@q.H[k].T,
                'parentworld':proper(b[q.g.parent[q.arm[k][0]]]),'L':np.asarray(Lt)}
    return out

def retarget(control,q,k,arm):
    c=control;L0,L1=c['L'];d=float(np.linalg.norm(c['goal']-c['S']));assert abs(L0-L1)<d<L0+L1
    if arm=='A':
        # Competent source segment-direction anatomical transfer, preserve lengths and rolls.
        u,v=c['U'],c['V']
    else:
        assert arm=='B'
        along=(L0*L0+d*d-L1*L1)/(2*d);radius=np.sqrt(L0*L0-along*along)
        e=along*c['axis']+radius*c['pole']
        u=unit(e);v=unit(c['goal']-c['S']-e)
    RU=frame(u,c['normal'])@R.from_rotvec([0,c['roll'][0],0]).as_matrix()@q.L[k][0].T
    RL=frame(v,c['normal'])@R.from_rotvec([0,c['roll'][1],0]).as_matrix()@q.L[k][1].T
    RH=c['handworld']
    matrices=np.array([c['parentworld'].T@RU,RU.T@RL,RL.T@RH])
    assert np.max(abs(np.linalg.det(matrices)-1))<1e-9
    return R.from_matrix(matrices).as_quat()
