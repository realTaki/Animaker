"""Actual equal material observation budget. Does not read any native joint position/transform or held pose."""
from qualify import *
def main():
 g=PosedGLB(SRC);z=np.load(D/'private-source-material-roster.npz');rows={a:[]for a in 'AB'};exact={a:[]for a in 'AB'}
 for a in 'AB':
    poses=[TRAIN[SINGLE]]if a=='A'else TRAIN;N=9 if a=='A'else 3
    for c,p in poses:
      tm=p*g.clip_length(c);pose=g.parts(only=[OWNER],clip=c,time=tm)[0].points;rec={'clip':c,'phase':p,'time':tm,'groups':{}};raw={'clip':c,'phase':p,'time':tm,'groups':{}}
      for n in GROUPS:
         i=z[n+'_raw9'][:N];P=z[n+'_rest9'][:N];Q=pose[i];rec['groups'][n]={'rest_xyz':P.tolist(),'posed_xyz_rounded':quant(Q).tolist()};raw['groups'][n]={'rest_xyz':P.tolist(),'posed_xyz_rounded':Q.tolist()}
      rows[a].append(rec);exact[a].append(raw)
 out={'scope':'equal18 actual native 3D posed material homologues per arm, known pure original W owner IDs; source neutral material P exact; same measurement precision0.1mm; no native joint coordinates/transforms or actual held states','common_derived_neutral_group_prior':z['prior'].tolist(),'arms':rows}
 (D/'private-training-observations.json').write_text(json.dumps(out,indent=2)+'\n');(D/'private-training-exact-precision-diagnostic.json').write_text(json.dumps({'scope':'same measured real native material rows without quantization, sensitivity report only after primary estimate freeze','common_derived_neutral_group_prior':z['prior'].tolist(),'arms':exact},indent=2)+'\n')
if __name__=='__main__':main()
