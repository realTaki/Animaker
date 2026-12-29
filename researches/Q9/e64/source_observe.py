"""Read actual known source/pose domains exactly. No alternate broadphase or exact strict labels here."""
from pathlib import Path
import os,json,hashlib,time,numpy as np
from posed_glb import PosedGLB
D=Path(__file__).resolve().parent
SOURCES={'Willow':(Path(os.environ['ANIMAKE_WILLOW_NATIVE']), '6dbfb16f49472451c39d489396e7d876bba6bd6720e206de64390028b3b07150'),'GirlA':(Path(os.environ['ANIMAKE_GIRLA_NATIVE']),'3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2')}
STATES=[('W0','Willow',None),('W073','Willow',.73),('W217','Willow',2.17),('G0','GirlA',None)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def source(name):
 loc,sig=SOURCES[name];assert sha(loc)==sig;m=PosedGLB(loc);roi={x[2]for x in m.surfaces()if(x[2].startswith('Willow hair v2 |')if name=='Willow'else x[3].get('material')==1)};parts=[];F=[];ch=[];off=0
 for a in m.parts():
  u,iv=np.unique(a.triangles,return_inverse=True);ff=iv.reshape(-1,3);parts.append((a.name,a.triangles,u));F.append(ff+off);ch.append(np.full(len(ff),a.name in roi,bool));off+=len(u)
 F=np.vstack(F);ch=np.concatenate(ch);expected=(59960,12440,34,82) if name=='Willow'else (14423,3475,3,9);assert (len(F),int(ch.sum()),len(roi),len(parts))==expected
 clips=[(x['name'],m.clip_length(x['name']))for x in m.doc.get('animations',[])];assert ('Willow_idle_turn_demo',4.)in clips if name=='Willow'else clips==[]
 return m,parts,F,ch,clips

def get_pose(m,parts,t):
 a=m.parts(clip='Willow_idle_turn_demo',time=t)if t is not None else m.parts();assert len(a)==len(parts);p=[]
 for x,(name,source_F,u)in zip(a,parts):assert x.name==name and np.array_equal(x.triangles,source_F);p.append(x.points[u])
 P=np.vstack(p);assert P.ndim==2 and P.shape[1]==3 and np.isfinite(P).all();return P

def main():
 assert not(D/'qualification.json').exists();start=time.monotonic();src={n:source(n)for n in SOURCES};rows=[];rest={}
 for block,n,t in STATES:
  m,parts,F,ch,clips=src[n];P=get_pose(m,parts,t);v=P[F];r=np.linalg.norm(v-v.mean(1)[:,None],axis=2).max(1)*1000;assert np.isfinite(r).all() and min(r)>0;rr=np.percentile(r,[0,25,50,75,90,95,99,100]);sel=np.unique(F[ch]);d=np.zeros(len(sel))
  if t is None:rest[n]=P.copy()
  else:d=np.linalg.norm(P[sel]-rest[n][sel],axis=1)*1000
  pp=D/'private/input'/f'{block}.npz';np.savez_compressed(pp,P=P,F=F,ch=ch);row={'block':block,'source':n,'source_sha256':SOURCES[n][1],'actual_original_clip':'Willow_idle_turn_demo'if t is not None else None,'time_s':t,'original_T':len(F),'selected_ROI_T':int(ch.sum()),'actual_native_raw_primitive_used_vertices':len(P),'source_clips':clips,'source_stable_face_indices_sha256':digest(F),'source_original_ROI_sha256':digest(ch),'actual_pose_geometry_sha256':digest(P),'source_radius_mm_percentiles_0_25_50_75_90_95_99_100':rr.tolist(),'radius_max_to_median':float(rr[-1]/rr[2]),'actual_selected_ROI_max_motion_mm':float(d.max()),'actual_selected_ROI_frac_move_ge1mm':float((d>=1).mean()),'private_input_sha256':sha(pp)};rows.append(row);print(row,flush=True)
 w=[r for r in rows if r['source']=='Willow'];n=[r for r in w if r['time_s']is not None];g={'Q1_exact_source_native_topology_and_ROI':len(rows)==4 and len(set(x['source_stable_face_indices_sha256']for x in w))==1 and len(set(x['source_original_ROI_sha256']for x in w))==1,'Q2_actual_native_distinct_pose_motion':len(n)==2 and len(set(x['actual_pose_geometry_sha256']for x in w))==3 and all(x['actual_selected_ROI_max_motion_mm']>=1 and x['actual_selected_ROI_frac_move_ge1mm']>=.10 for x in n),'Q3_actual_radius_structure_and_ROI':all(x['radius_max_to_median']>=3 and x['selected_ROI_T']>0 for x in rows)};o={'blocks':rows,'gates':g,'qualified':all(g.values()),'alternative_broadphase_generated':False,'new_pose_candidate_pairs_read':False,'strict_labels_read':False,'actual_source_acquisition_wall_s':time.monotonic()-start};dump(D/'qualification.json',o);print(json.dumps(o,indent=2),flush=True)
if __name__=='__main__':main()
