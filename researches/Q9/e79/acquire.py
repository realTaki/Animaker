"""Only known source matrices, local source support roster and actual observed rounded 3D material point coordinates. No true source W values or slot ordering."""
from qualify import *
def main():
 g=PosedGLB(SRC);z=np.load(D/'private-source-domain.npz');rep=z['rep'];ids=z['ids'];i,k,n,p=next(x for x in g.surfaces()if x[2]==OWNER);skin=g.doc['skins'][g.nodes[i]['skin']];P=g.array(p['attributes']['POSITION'])[rep];M=np.stack([matrices(g,skin,ids,c,f)for c,f in TRAIN]);A=design(M,np.c_[P,np.ones(len(P))]);Q=np.stack([g.parts(only=[OWNER],clip=c,time=f*g.clip_length(c))[0].points[rep]for c,f in TRAIN],1).reshape(len(rep),-1);Q=np.round(Q/STEP)*STEP
 np.savez_compressed(D/'private-observed-design.npz',A=A,Q=Q)
 (D/'acquisition-receipt.json').write_text(json.dumps({'source_sha256':SHA(SRC),'actual_observed_source_material_points':len(rep),'actual_real_observed_scalar_count':int(Q.size),'observed_known_native_bone_names':BONES,'source_W_slots_or_true_values_in_input':False,'actual_train_pose_roster':TRAIN,'source_domain_sha256':SHA(D/'private-source-domain.npz'),'source_observed_design_sha256':SHA(D/'private-observed-design.npz')},indent=2)+'\n')
if __name__=='__main__':main()
