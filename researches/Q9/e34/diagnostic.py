"""Post-evaluation analysis only: actual source/B fixed outputs, no candidate or threshold changes."""
import sys,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from constants import *
from dq_native import Wrist,held,PosedGLB
sys.path.insert(0,'${ANIMAKE_RASTER_BUILD_ROOT}')
from render import render
norm=lambda x:np.linalg.norm(x,axis=-1)
a=PosedGLB(SOURCE);b=PosedGLB(D/'private-B.glb');w=Wrist(a);e=json.loads((D/'evaluation-result.json').read_text())
P=w.P;F=w.F;_,ix,inv=np.unique(np.round(P,7),axis=0,return_index=True,return_inverse=True);G=inv[F];sel=w.sel[F].any(1);p=P[ix];edge=np.unique(np.sort(G[sel][:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0);rest=norm(p[edge[:,0]]-p[edge[:,1]])
elig=w.sel[ix];both=elig[edge].all(1);boundary=~both;align=abs(((p[edge[:,1]]-p[edge[:,0]])/rest[:,None])@w.axis)
groups={'both_eligible':both,'one_eligible_boundary':boundary,'axial_abs_cos_gt_.6':align>.6,'transverse_abs_cos_lt_.3':align<.3}
strains={'A':[],'B':[]};worst={}
for c,rr in held(a).items():
 for r in rr:
  t=r['time'];pA=a.parts(only=(NAME,),clip=c,time=t)[0].points[ix];pB=b.parts(only=(NAME,),clip=c,time=t)[0].points[ix]
  for lab,X in [('A',pA),('B',pB)]:
   strain=abs(norm(X[edge[:,0]]-X[edge[:,1]])/rest-1);strains[lab].append(strain)
   m=int(np.argmax(strain));z={'clip':c,'actual_time':t,'physical_edge_ids':edge[m].tolist(),'rest_length_mm':float(rest[m]*1000),'posed_length_mm':float(norm(X[edge[m,0]]-X[edge[m,1]])*1000),'strain':float(strain[m]),'both_original_eligible':bool(both[m]),'abs_rest_axis_cos':float(align[m]),'native_raw_representative_ids':ix[edge[m]].tolist()}
   if lab not in worst or z['strain']>worst[lab]['strain']:worst[lab]=z
A=np.array(strains['A']);B=np.array(strains['B']);summary={k:{'selected_actual_edges':int(mask.sum()),'A_p95_max':np.percentile(A[:,mask],[95,100]).tolist(),'B_p95_max':np.percentile(B[:,mask],[95,100]).tolist()}for k,mask in groups.items()if mask.any()}
# Actual native source known rotation and relative torso transform over problematic rapid interval.
from scipy.spatial.transform import Rotation
rapid=[]
for c in CLIPS:
 row=held(a)[c][0]
 for t in (row['time'],row['midpoint'],row['next']):
  _,M=w.pose(c,t);r=M[0,:3,:3].T@M[1,:3,:3];rot=Rotation.from_matrix(r);q=rot.as_quat();axis=w.axis;q2=q[:3]@axis;tw=np.rad2deg(2*np.arctan2(q2,q[3]));tw=(tw+180)%360-180
  rd={'clip':c,'actual_time':t,'relative_rigid_rotation_deg':float(rot.magnitude()*180/np.pi),'actual_axial_twist_deg':float(tw),'quaternion_real_pair_abs_dot':float(abs(q[3]))}
  rapid.append(rd)
out={'scope':'post-evaluation fixed native output diagnostics only, no new fit or threshold','actual_edge_groups':summary,'actual_largest_edge_strain_occurrence':worst,'rapid_native_transform_keys_and_midpoints':rapid,'actual_candidate_sha256':e['B_sha256']}
(D/'actual-mechanism-diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
# Technical visualization at fixed fresh Run_Guard 6/60: original true actual wrist mesh isolated only for reading (contacts are full context).
row=next(z for z in held(a)['Run_Guard']if z['frame60']==6);t=row['time'];c='Run_Guard';pa=a.parts(only=(NAME,),clip=c,time=t)[0].points[ix];pb=b.parts(only=(NAME,),clip=c,time=t)[0].points[ix]
ed=np.unique(np.sort(G[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0);Agraph=coo_matrix((np.ones(len(ed)),(ed[:,0],ed[:,1])),shape=(len(ix),len(ix))).tocsr();_,lab=connected_components(Agraph+Agraph.T,directed=False);comp=np.unique(lab[elig]);assert len(comp)==1;mf=(lab[G]==comp[0]).all(1);assert mf.sum()==8846
center,frame=w.camera(c,t);fig,ax=plt.subplots(2,2,figsize=(9,8.5),layout='constrained')
for k,(name,X)in enumerate((('Original LBS',pa),('Local DQS',pb))):
 X=(X-center)@frame
 _,cl,wire,ids=render(X,G[mf],90,0,.16,512,sel[mf].astype('i4'))
 img=np.repeat(cl[:,:,None],3,axis=2).astype(float);mask=ids==1;img[mask]=.45*img[mask]+.55*np.array([75,172,197]);ax[0,k].imshow(np.uint8(img));ax[0,k].set(title=name+' (actual isolated hand)');ax[0,k].axis('off')
loops=[r for r in json.loads((D/'private-material-loops.json').read_text())['actual_weight_level_loops']if r['qualified']]
for k,r in enumerate(loops):
 q=np.array(r['actual_loop_edge_ids']);s=np.array(r['edge_barycentric_t']);at=lambda P:P[q[:,0]]*(1-s[:,None])+P[q[:,1]]*s[:,None]
 ref=at(p);ref-=ref.mean(0);_,_,vh=np.linalg.svd(ref,full_matrices=False)
 for nm,X,col in [('Bind native',p,'#888888'),('Actual LBS',pa,'#b24239'),('Actual DQS',pb,'#257e92')]:
  src=at(X);src-=src.mean(0);U,S,V=np.linalg.svd(src.T@ref);R=U@V
  if np.linalg.det(R)<0:U[:,-1]*=-1;R=U@V
  v=(src@R)@vh[:2].T;v=np.vstack([v,v[0]]);ax[1,k].plot(v[:,0]*1000,v[:,1]*1000,color=col,lw=2,label=nm)
 ax[1,k].axis('equal');ax[1,k].set(title=f'Actual native material loop hand weight {r["level"]:.2f}',xlabel='mm (rigid aligned, no scale)',ylabel='mm');ax[1,k].legend(fontsize=8);ax[1,k].grid(alpha=.2)
fig.suptitle('Actual fresh Run_Guard .100s | geometric readback, not a new fit\nIsolated source hand for legibility only; full actual context scored independently',fontsize=12)
fig.savefig(D/'actual-material-area-diagnostic.jpg',dpi=155)
print(json.dumps(out,indent=2))
