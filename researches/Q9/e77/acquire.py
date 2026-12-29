"""Only actual geometry-selected dev material observations; no source W, labels, held material or new held pose input."""
from qualify import *
def main():
 g=PosedGLB(SRC);z=np.load(D/'private-geometry-material-roster.npz');idx=z['dev'];P=z['P'][idx];rows=z['rows'][idx];T=np.stack([quant(g.parts(only=[OWNER],clip=c,time=ph*g.clip_length(c))[0].points[rows])for c,ph in TRAIN])
 np.savez_compressed(D/'private-dev-observations.npz',P=P,Q=T)
 (D/'acquisition-receipt.json').write_text(json.dumps({'source_sha256':SHA(SRC),'actual_dev_material_rows':len(P),'actual_train_pose_roster':TRAIN,'actual_pose_observations':int(len(P)*len(T)),'observed_coordinates':int(T.size),'material_geometry_roster_sha256':SHA(D/'private-geometry-material-roster.npz'),'actual_held_labels_or_native_weights_present':False,'source_input_sha256':SHA(D/'private-dev-observations.npz')},indent=2)+'\n')
if __name__=='__main__':main()
