"""Development-only actual source material roll + edge strain; no candidate."""
from qualify import *
def matpoints(P,L):
 a=np.array(L);i=a[:,0].astype(int);j=a[:,1].astype(int);z=a[:,2,None];return (1-z)*P[i]+z*P[j]
def roll(P,reference,axis):
 a=reference-reference.mean(0);b=P-P.mean(0)
 a-=np.outer(a@axis,axis);b-=np.outer(b@axis,axis)
 c=(a*b).sum();s=(np.cross(a,b)@axis).sum()
 return np.degrees(np.arctan2(s,c))
def main():
 s=Source();loops=json.loads((D/'private-source-loops.json').read_text())
 edges=np.unique(np.sort(np.concatenate([s.F[:,[0,1]],s.F[:,[1,2]],s.F[:,[2,0]]]),axis=1),axis=0)
 hw=s.hw[s.ix];support=hw>0;edge=edges[support[edges].any(1)]
 orig_len=np.linalg.norm(s.P[edge[:,0]]-s.P[edge[:,1]],axis=1);assert orig_len.min()>1e-8
 restinv=np.linalg.inv(s.world[s.r])
 local=lambda p,m:p@m[:3,:3].T+m[:3,3]
 refs={k:local(matpoints(s.P,L),restinv)for k,L in loops.items()}
 pos=(s.P-s.origin)@s.axis/s.length
 results=[]
 for ph in DEV:
   when=s.duration*ph;m=s.moves(when);a,cond=s.twist(m);raw,_=s.posed(m);p=raw[s.ix];world=s.g.world(moved=m);inv=np.linalg.inv(world[s.r])
   ringroll={k:float(roll(local(matpoints(p,L),inv),refs[k],s.localaxis))for k,L in loops.items()}
   rr=np.r_[0,list(ringroll.values()),np.degrees(a)];x=np.r_[0,list(map(float,ringroll.keys())),1.]
   rollgradient=np.diff(rr)/np.diff(x)
   length=np.linalg.norm(p[edge[:,0]]-p[edge[:,1]],axis=1);strain=np.abs(length/orig_len-1)
   groups={}
   for k,l,h in [('forearm',.0,.8),('wrist_palm',.8,1.25)]:
      z=((pos[edge].mean(1)>=l)&(pos[edge].mean(1)<h))
      groups[k]={'edges':int(z.sum()),'p95_abs_strain_pct':float(np.percentile(strain[z],95)*100),'max_abs_strain_pct':float(strain[z].max()*100)}
   results.append({'phase':ph,'actual_twist_deg':float(np.degrees(a)),'material_section_roll_deg':ringroll,'source_max_abs_roll_gradient_deg_per_forearm':float(abs(rollgradient).max()),'max_adjacent_roll_jump_deg':float(abs(np.diff(rr)).max()),'all_helper_support_edge_count':len(edge),'all_helper_support_p95_abs_strain_pct':float(np.percentile(strain,95)*100),'groups':groups})
 (D/'source-mechanism.json').write_text(json.dumps({'development_only':True,'held_not_run':HELD,'source_roll_positions_u':x.tolist(),'mechanism_not_ideal_truth':'orthogonal material section best-fit roll in native moving lowerarm bind frame; true distal wrist axial motion included as terminal control; gradient is smoothness proxy not anatomical error','rows':results},indent=2)+'\n')
if __name__=='__main__':main()
