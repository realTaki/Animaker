"""Source-only actual native rigid material groups and hinge-motion qualification,
without recovering any joint line/pivot or reading held actual point states."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;C=Path('ANIMAKE_LOCAL_PATHS/e85/p001');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB
S=C/'dist/pilot/anime-pilot-quad.glb';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
OWNER='Legs/0';GROUPS=['thigh_l','calf_l'];DEV_CLIP='Walk_Loop';DEV=[.14,.42,.71];HELD=[('Run_Loop',.23),('Run_Loop',.61),('Guard',.37),('Guard',.83),('Jump_Land',.27)]
QUANT=.0001
def unit(x):return x/np.linalg.norm(x)
def nearest(x,y):return np.sum((x-y)**2,axis=1)
def fps(P,cand,n,exclude=()):
    cand=np.asarray(cand,int);cand=cand[~np.isin(cand,np.asarray(exclude,int))]
    assert len(cand)>=n;cent=P[cand].mean(0);start=cand[np.argmin(nearest(P[cand],cent))]
    got=[start];d=nearest(P[cand],P[start])
    for i in range(1,n):
        j=cand[np.argmax(d)];got.append(j);d=np.minimum(d,nearest(P[cand],P[j]))
    assert len(set(got))==n;return np.asarray(got,int)
def rounded(p):return np.rint(p/QUANT)*QUANT
def rigid(X,Y):
    xc=X.mean(0);yc=Y.mean(0);u,sv,vt=np.linalg.svd((X-xc).T@(Y-yc));R=vt.T@np.diag([1,1,np.linalg.det(vt.T@u.T)])@u.T;t=yc-R@xc
    err=np.linalg.norm(X@R.T+t-Y,axis=1)*1000
    return R,t,sv,err
def parts(g,c=None,p=None):return g.parts(only=[OWNER],clip=c,time=0 if c is None else p*g.clip_length(c))[0].points
def main():
  tic=time.monotonic();assert sha(S)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
  g=PosedGLB(S);N={v.get('name'):i for i,v in enumerate(g.nodes)};node,_,_,pr=next(x for x in g.surfaces()if x[2]==OWNER)
  at=pr['attributes'];W=g.array(at['WEIGHTS_0']);J=g.array(at['JOINTS_0']);Jid=np.asarray(g.doc['skins'][g.nodes[node]['skin']]['joints'])[J];P=parts(g);assert len(P)==len(W)
  ids=[];groups=[]
  for n in GROUPS:
      j=N[n];mask=(W>0)&(Jid!=j);m=(~mask.any(1))&(np.sum(np.where(Jid==j,W,0),axis=1)==1)
      p=np.flatnonzero(m);_,ii=np.unique(P[p],axis=0,return_index=True);ix=p[np.sort(ii)];assert len(ix)>100
      ids.append(ix);groups.append({'name':n,'source_node':j,'real_pure_raw':int(m.sum()),'real_pure_unique_material':len(ix),'true_author_W_pure_membership_oracle_only':True})
  Daxis=unit(P[ids[0]].mean(0)-P[ids[1]].mean(0))
  marker=[];probe=[];facing=[]
  for i,gp in enumerate(ids):
    val=P[gp]@Daxis;order=np.argsort(val if i==0 else -val,kind='stable');near=gp[order[:int(.2*len(gp))]]
    a=fps(P,near,24);b=fps(P,gp,24,a);m=np.r_[a,b];prb=fps(P,gp,32,m)
    groups[i].update(marker_count=len(m),near_joint_side_count=24,held_probe_count=len(prb),actual_marker_neutral_extent_mm=(np.ptp(P[m],axis=0)*1000).tolist(),observed_neutral_singular_values_mm=(np.linalg.svd(P[m]-P[m].mean(0),compute_uv=False)*1000).tolist())
    assert not np.intersect1d(m,prb).size
    marker.append(m);probe.append(prb);facing.append(a)
  marker=np.array(marker);probe=np.array(probe);neutral=rounded(P[marker]);posed=[];dev=[]
  # Actual source dev observations only, no relative hinge estimator.
  for ph in DEV:
     p=parts(g,DEV_CLIP,ph);Y=rounded(p[marker]);posed.append(Y);row={'phase':ph,'groups':[]}
     for i,n in enumerate(GROUPS):
        _,_,sv,e=rigid(neutral[i],Y[i]);row['groups'].append({'name':n,'actual_quantized_rigid_fit_RMS_mm':float(np.sqrt(np.mean(e*e))),'actual_quantized_rigid_fit_max_mm':float(e.max()),'condition':float(sv[0]/sv[-1])})
     dev.append(row)
  # Qualify authored near-axis metadata without exporting any axis vector or pivot to fitter.
  native=[]
  for c in [DEV_CLIP,'Run_Loop','Guard','Jump_Land']:
     ch=next(x for x in g.clip(c)['channels']if x['target']['node']==N[GROUPS[1]]and x['target']['path']=='rotation')
     v=g.array(g.clip(c)['samplers'][ch['sampler']]['output']);R=Rotation.from_quat(v);delta=(R*R[0].inv()).as_rotvec()*180/np.pi
     _,sv,V=np.linalg.svd(delta,full_matrices=False);off=np.linalg.norm(delta-(delta@V[0])[:,None]*V[0],axis=1)
     native.append({'actual_source_clip':c,'original_rotation_key_count':len(v),'actual_primary_rotation_max_deg':float(abs(delta@V[0]).max()),'actual_author_off_axis_rms_deg':float(np.sqrt(np.mean(off**2))),'actual_author_off_axis_max_deg':float(off.max())})
  # Input bundle intentionally contains only observed homogeneous material positions
  # and group roles; no source pivot, rotation matrices, source W, source mesh or held states.
  np.savez_compressed(D/'private-dev-observations.npz',neutral=neutral,posed=np.asarray(posed))
  np.savez_compressed(D/'private-marker-identity.npz',marker=marker,probe=probe)
  out={'scope':'actual source original Pilot native Legs rigid proximal/distal material groups. Pure author W membership granted oracle to select known homogeneous source marker groups, no W values/native joint transforms or true pivot sent to fit. Real rounded source 3D known homologous positions, not detected/image/capture. Source author clip metadata checks true hinge, no axis coordinates. Actual held samples not acquired. A rest-only geometric estimate vs B additional three posed observation frames; different evidence cost explicit, same native source marker roster, no general detector or rig edit.',
       'source_sha256':sha(S),'owner':OWNER,'actual_raw_vertices':len(P),'point_rounding_mm':QUANT*1000,'groups':groups,'actual_dev_roster':{'clip':DEV_CLIP,'phases':DEV},'actual_held_roster_unread':HELD,'dev_rigid_fit':dev,
       'actual_author_local_rotation_metadata_only':native,'private_observation_sha256':sha(D/'private-dev-observations.npz'),'private_identity_sha256':sha(D/'private-marker-identity.npz'),'elapsed_s':time.monotonic()-tic,
       'qualification':all(x['actual_quantized_rigid_fit_RMS_mm']<=.15 and x['actual_quantized_rigid_fit_max_mm']<=.3 and x['condition']<=100 for r in dev for x in r['groups'])and all(x['actual_author_off_axis_max_deg']<.1 and x['actual_primary_rotation_max_deg']>20 for x in native)}
  (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
