"""Actual source-only orientation custody. Decompose each actual arm bone into fixed local child axis and a single oracle roll around a true plane-relative frame. No candidate/held."""
from scout import *
from scipy.spatial.transform import Rotation
def frame(direction,reference):
 y=unit(direction);x=unit(reference-y*(reference@y));z=np.cross(x,y)
 return np.column_stack((x,y,z))
def proper(M):
 u,_,v=np.linalg.svd(M[:3,:3]);return u@v
def roll(A):
 # angle around canonical y axis; rotation matrix [cos,0,sin;0,1,0;-sin,0,cos]
 return float(np.arctan2(A[0,2]-A[2,0],A[0,0]+A[2,2]))
def main():
 g=PosedGLB(SRC);ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ['upperarm_l','lowerarm_l','hand_l']];world0=g.world();bases=[frame(np.array(g.nodes[i]['translation']),np.array([1.,0.,0.]))for i in arm[1:]]
 rows=[]
 for f in DEV:
  world=g.world(moved=g._at_time(CLIP,f*g.clip_length(CLIP)));a,e,h=[world[k][:3,3]for k in arm];axis=unit(h-a);out=unit(e-a-axis*((e-a)@axis));normal=unit(np.cross(out,axis));rr=[]
  for j,(i,L) in enumerate(zip(arm[:2],bases)):
   B=frame((e-a)if j==0 else (h-e),normal);R=proper(world[i]);A=B.T@R@L;an=roll(A);rec=B@Rotation.from_rotvec(np.array([0,an,0])).as_matrix()@L.T;err=Rotation.from_matrix(rec.T@R).magnitude()*180/np.pi
   rr.append({'bone':g.nodes[i]['name'],'oracle_scalar_roll_deg':float(np.degrees(an)),'source_reconstruction_angle_error_deg':float(err),'source_matrix_scale_error':float(np.max(abs(world[i][:3,:3].T@world[i][:3,:3]-np.eye(3))))})
  rows.append({'phase':f,'rows':rr})
 out={'scope':'actual native source development only, exact bone direction/hinge frame + one source oracle scalar roll per segment. Future fit gets scalar roll, not source position or full source segment orientation. No ideal source motion claim, no held samples.','actual_local_child_lengths_mm':[float(np.linalg.norm(g.nodes[i]['translation'])*1000)for i in arm[1:]],'rows':rows,'max_source_reconstruction_angle_error_deg':max(z['source_reconstruction_angle_error_deg']for r in rows for z in r['rows'])}
 (D/'source-frame-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
