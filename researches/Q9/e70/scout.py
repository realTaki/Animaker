"""Actual native source qualification only, no arm candidate. Known material source marker oracle evaluated in complete source context."""
import sys,hashlib,json,time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}');sys.path.insert(0,str(C/'base/qa'))
from posed_glb import PosedGLB,join
from render_views import Camera
from crossing_witness_visibility import OpaqueOrthographicView
SRC=C/'dist/pilot/anime-pilot-quad.glb';SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
CLIP='Idle_Glove';DEV=[.05,.20,.35,.50,.65,.80,.95];HELD=[.11,.27,.43,.57,.71,.88];VIEWS=[(-45,15),(135,15),(180,15),(0,-35)]
def unit(v):return v/np.linalg.norm(v)
def fps(p,N):
    # Deterministic spread across actual original sampled native material points; no posed truth or observed color.
    i=int(np.argmin(p[:,0]));sel=[i];dist=np.linalg.norm(p-p[i],axis=1)
    while len(sel)<min(N,len(p)):
        i=int(np.argmax(dist));assert i not in sel;sel.append(i);dist=np.minimum(dist,np.linalg.norm(p-p[i],axis=1))
    return np.array(sel)
def visible(view,z,ownerid):
 if np.any(z[:2]<0)or np.any(z[:2]>=640):return False
 bi=tuple(np.floor(z[:2]/view.tile).astype(int));ii=view.bins.get(bi,np.empty(0,int))
 if not len(ii):return False
 b=view.bary(ii,z);ok=(b>=-1e-9).all(1)&(b<=1+1e-9).all(1);ii=ii[ok];b=b[ok]
 if not len(ii):return False
 d=np.einsum('ij,ij->i',b,view.tr[ii,:,2]);top=d.max();tie=(top-d)<=1e-7;ok=abs(d-z[2])<=1e-7
 return bool(top-z[2]<=1e-7 and (ok&tie&(view.owner[ii]==ownerid)).any() and (view.owner[ii[tie]]==ownerid).all())
def main():
 t0=time.monotonic();g=PosedGLB(SRC);assert SHA(SRC)=='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
 assert all(x.get('alphaMode','OPAQUE')=='OPAQUE'for x in g.doc['materials']);ids={n.get('name'):i for i,n in enumerate(g.nodes)};W=g.world();arm=[ids[x]for x in ['upperarm_l','lowerarm_l','hand_l']];el=W[arm[1]][:3,3]
 parts0=g.parts();sources={};catalogue=[]
 for i,k,n,p in g.surfaces():
    if n not in ('Torso/0','Coat/0'):continue
    attr=p['attributes'];P=g.array(attr['POSITION']);J=g.array(attr['JOINTS_0']);w=g.array(attr['WEIGHTS_0']);sk=g.doc['skins'][g.nodes[i]['skin']];jset=np.array([sk['joints'].index(a)for a in arm[:2]])
    sup=np.where(np.isin(J,jset),w,0).sum(1)/w.sum(1);dist=np.linalg.norm(P-el,axis=1);row=np.flatnonzero((sup>=1-1e-8)&(dist<.09)&(dist>.015));uniq,idx=np.unique(P[row],axis=0,return_index=True);q=row[idx[fps(uniq,128)]]
    assert len(q)==128;ownerid=next(j for j,z in enumerate(parts0)if z.name==n)
    sources[n]={'rows':q,'physical_candidates':len(uniq),'ownerid':ownerid}
    catalogue.extend([(n,int(j))for j in q])
 Dv=[];visibility=np.zeros((len(VIEWS),len(DEV),len(catalogue)),bool);sens=np.zeros_like(visibility,dtype=float);cond=np.zeros((len(VIEWS),len(DEV)));coords=np.zeros((*visibility.shape,2));pole=[]
 for di,ph in enumerate(DEV):
    T=ph*g.clip_length(CLIP);M=g._at_time(CLIP,T);world=g.world(moved=M);a,e,h=[world[k][:3,3]for k in arm];ax=unit(h-a);p=e-a;u=p-ax*(p@ax);rad=np.linalg.norm(u);pole.append((world[g.parent[arm[0]]][:3,:3].T@unit(u)).tolist());parts=g.parts(clip=CLIP,time=T);v,f,owner=join(parts);one=np.concatenate([np.full(len(p.triangles),not p.two_sided,bool)for p in parts]);marks=np.vstack([parts[k['ownerid']].points[k['rows']]for k in sources.values()]);der=np.cross(ax,marks-a)
    # Fixed camera world center and .85m span; no held poses or candidate.
    for ci,(yaw,pitch) in enumerate(VIEWS):
       cam=Camera((.22,1.17,.09),.85,yaw,pitch,size=(640,640));view=OpaqueOrthographicView(v,f,owner,cam,one);xy=cam(marks);coords[ci,di]=xy[:,:2];derxy=der@cam.axes[:2].T*640/.85;sens[ci,di]=np.linalg.norm(derxy,axis=1)*np.pi/180;cond[ci,di]=abs(ax@cam.axes[2])
       start=0
       for k in sources.values():
          end=start+len(k['rows']);visibility[ci,di,start:end]=[visible(view,z,k['ownerid'])for z in xy[start:end]];start=end
       print(ph,yaw,pitch,'visible',int(visibility[ci,di].sum()),'condition',cond[ci,di], 'seconds',time.monotonic()-t0,flush=True)
       if time.monotonic()-t0>160:raise RuntimeError('source visibility cap')
    Dv.append({'phase':ph,'true_circle_radius_mm':float(rad*1000),'actual_world_upper_length_mm':float(np.linalg.norm(e-a)*1000),'actual_world_lower_length_mm':float(np.linalg.norm(h-e)*1000),'actual_native_span_mm':float(np.linalg.norm(h-a)*1000)})
 Cvs=[];eligible=[]
 for ci,(yaw,pitch) in enumerate(VIEWS):
    common=visibility[ci].all(0);low=sens[ci].min(0);# 2DOF projected circle minor ratio and one marked surface derivative
    strong=(cond[ci].min()>=.20)&common&(low>=.25)
    Cvs.append({'yaw':yaw,'pitch':pitch,'actual_visible_counts':visibility[ci].sum(1).tolist(),'common_7_count':int(common.sum()),'condition_min':float(cond[ci].min()),'min_sensitivity_px_per_deg_max_among_common':float(low[common].max())if common.any()else None,'qualified_marker_count':int(strong.sum())})
    eligible.extend((float(low[k]),ci,int(k))for k in np.flatnonzero(strong))
 selected=max(eligible,key=lambda x:(x[0],-x[1],-x[2]))if eligible else None
 out={'source_sha256':SHA(SRC),'actual_author_clip':CLIP,'duration':g.clip_length(CLIP),'development_phases':DEV,'held_phases_unread':HELD,'native_source_camera_center_m':[.22,1.17,.09],'span_m':.85,'image_px':640,'known_material_source_candidates':{n:{'physical':k['physical_candidates'],'fixed_sampled_rows':len(k['rows'])}for n,k in sources.items()},'source_only_marker_correspondence_oracle':'native exact source material raw row known; projected actual visible geometry in full source context, no automatic detection, no target elbow detail supplied in future fitter except oracle wrist/roll','actual_dev_roi':Dv,'actual_dev_pole_local':pole,'camera_rows':Cvs,'chosen_marker':None,'elapsed_s':time.monotonic()-t0}
 if selected:
    lo,ci,j=selected;out['chosen_marker']={'owner':catalogue[j][0],'actual_raw_row':catalogue[j][1],'yaw_pitch':VIEWS[ci],'actual_min_projected_sensitivity_px_per_deg':lo,'actual_dev_projection_ellipse_minor_major_ratio':cond[ci].tolist(),'actual_dev_sensitivity_px_per_deg':sens[ci,:,j].tolist(),'actual_dev_visible_source_pixel_xy':coords[ci,:,j].tolist()}
 np.savez_compressed(D/'private-source-marker-scout.npz',visible=visibility,sensitivity=sens,projection_condition=cond,coords=coords)
 (D/'source-qualification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
