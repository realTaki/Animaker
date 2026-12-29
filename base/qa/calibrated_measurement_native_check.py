"""Engineering readback: authorized native GirlA cat-ear material station observations.

The source determines which *actual fixed material point* is being annotated and
its continuous-ray visibility in the full native context. Only rounded 2D
pixel centers and declared visibility enter the measurement operator. The
source point, mesh, hidden truth and separate elevated views are evaluator-only.
This is not automatic correspondence, image reconstruction, new mesh or Q/e.
"""
import argparse
from pathlib import Path
import collections
import hashlib
import json
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE=Path(__file__).resolve().parent
SOURCE='3e8227dc015855987713dda4cac03ef842a403b700d86ac8c3cedd13738a24f2'
SHA=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
GATES=dict(min_angle_deg=12.,max_condition=30.,max_rms_px=1.25,max_error_px=2.5,min_views=2)
# Same source identity, different calibrated camera modality, held pitch only
# for numerical verification, not subject-generalization experimentation.
TRAIN=[(-150,0),(-90,0),(-45,0),(0,0),(45,0),(110,0)]
HELD=[(-75,25),(35,20)]
SIZE=(512,512)
SPAN=.28
DISTANCE=.85


def ray_intersection(T,origin,direction):
    """Independent continuous exact scene ray for source/evaluator visibility.
    All source primitive materials in this verified source are double-sided.
    Does not call the measurement adapter's inverse-ray function.
    Returns first physical face and forward metric distance.
    """
    a=T[:,0];e1=T[:,1]-a;e2=T[:,2]-a
    h=np.cross(direction,e2);det=np.einsum('ij,ij->i',e1,h)
    area=np.linalg.norm(np.cross(e1,e2),axis=1)
    ok=np.abs(det)>np.maximum(area*1e-10,1e-15)
    f=np.divide(1.,det,out=np.zeros_like(det),where=ok)
    s=origin-a;u=f*np.einsum('ij,ij->i',s,h)
    q=np.cross(s,e1);v=f*(q@direction);t=f*np.einsum('ij,ij->i',e2,q)
    hit=ok&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>0)
    at=np.flatnonzero(hit)
    if not len(at):return -1,np.inf
    j=int(at[np.argmin(t[at])]);return j,float(t[j])


def visible_ray(point,cam,T):
    if cam.distance is None:
        origin=point+cam.axes[2]*2.
        direction=-cam.axes[2]
    else:
        origin=cam.target+cam.axes[2]*cam.distance
        direction=(point-origin)/np.linalg.norm(point-origin)
    tid,t=ray_intersection(T,origin,direction)
    return tid,t,float(np.linalg.norm(point-origin))


def digest_array(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();assert SHA(a.source)==SOURCE
    a.out.mkdir(parents=True,exist_ok=True)
    sys.path[:0]=[str(HERE.parent.parent),str(a.repo)]
    from base.fit.calibrated_measurements import projection_jacobian,pixel_ray,pixel_support,triangulate_track,residual_row
    from base.fit.rest_handles import fit_handle_system
    from base.qa.posed_glb import PosedGLB
    from base.qa.render_views import Camera,raster,clay
    from PIL import Image,ImageDraw,ImageFont

    parts=PosedGLB(a.source).parts()
    assert all(p.two_sided for p in parts)
    offsets=np.cumsum([0]+[len(p.points) for p in parts])
    start=np.cumsum([0]+[len(p.triangles) for p in parts])
    P=np.vstack([p.points for p in parts]);F=np.vstack([p.triangles+offsets[i] for i,p in enumerate(parts)])
    T=P[F]
    assert len(F)==14423
    ind=[i for i,p in enumerate(parts) if p.name.startswith('kemomimi/')]
    assert len(ind)==2 and np.array_equal(parts[ind[0]].points,parts[ind[1]].points)
    native_p=parts[ind[0]].points
    native_f=np.vstack([parts[i].triangles for i in ind])
    global_ids=np.concatenate([np.arange(start[i],start[i+1]) for i in ind])
    # Exact existing positional weld convention (0.1 micrometre) only to label
    # the actual native component; the source triangles remain unchanged.
    w,iv=np.unique(np.rint(native_p*1e7).astype(np.int64),axis=0,return_inverse=True);f=iv[native_f]
    r,c=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]).T
    _,L=connected_components(coo_matrix((np.ones(len(r)),(r,c)),shape=(len(w),len(w))),directed=False)
    selected=np.flatnonzero(L[f[:,0]]==L[f[0,0]])
    assert len(selected)==392 and selected[0]==0
    tids=global_ids[selected]
    member=np.zeros(len(F),bool);member[tids]=True
    shell=T[tids]
    center=(shell.min((0,1))+shell.max((0,1)))/2

    # Fixed deterministic native face roster, selected before projection:
    # every seventh native triangle barycentric centroid. No coordinate
    # values supplied to the solver, whose input is built separately below.
    roster=selected[::7];marker_tids=global_ids[roster]
    marks=T[marker_tids].mean(1)
    # Real shell boundary (welded incidence). Use all edge midpoints, not a
    # projected silhouette extremum mislabeled as a material point.
    edges=collections.defaultdict(list)
    for i in selected:
       for j,k in [(0,1),(1,2),(2,0)]:
         u,v=f[i,j],f[i,k];edges[tuple(sorted((u,v)))].append((i,j,k))
    boundary=[x[0] for k,x in sorted(edges.items()) if len(x)==1]
    assert len(boundary)==58
    rail_tids=np.array([global_ids[i] for i,j,k in boundary])
    rail_ends=np.array([native_p[native_f[i,[j,k]]] for i,j,k in boundary])
    rail_points=rail_ends.mean(1)
    testpoints=np.vstack([marks,rail_points])
    testtids=np.r_[marker_tids,rail_tids]
    point_type=['material_centroid']*len(marks)+['material_boundary_midpoint']*len(rail_points)
    cameras={}
    for kind,D in [('ortho',None),('persp',DISTANCE)]:
      for split,angles in [('train',TRAIN),('held',HELD)]:
        for idx,(yaw,pitch) in enumerate(angles):
          name=f'{kind}-{split}-{idx}'
          cam=Camera(center,SPAN,yaw,pitch,SIZE,D)
          hit,_,near=raster(cam(P),F,cam.size,one_sided=False)
          cameras[name]={'cam':cam,'hit':hit,'near':near,'kind':kind,'split':split,
                         'world_proj':cam(testpoints)}
    # Each observation is source-assisted by actual material ID and continuous
    # full-context ray. A second, exact raster-pixel support qualification is
    # required. A true boundary is additionally next to a change in component
    # owner at that pixel so buried material edges do not become silhouettes.
    data={}
    stats=collections.Counter()
    for key,view in cameras.items():
      cam,hit=view['cam'],view['hit'];H,W=cam.size
      own=np.where(hit>=0,member[np.maximum(hit,0)].astype(np.int32),-1)
      raster_good=own==1
      for i,(p,tid,kind) in enumerate(zip(testpoints,testtids,point_type)):
        xy=view['world_proj'][i,:2]
        row={'view_id':key,'camera':cam,'visibility':'out_of_view'}
        if not (0<=xy[0]<W and 0<=xy[1]<H):
            data[i,key]=row;stats[(view['kind'],view['split'],kind,row['visibility'])]+=1;continue
        front,tt,ttrue=visible_ray(p,cam,T)
        # Exact same material face interior for a centroid. At a true boundary
        # accept a same-component coincident-depth face; the edge is a tie.
        ok=front==tid if kind=='material_centroid' else (front>=0 and member[front])
        if not ok or abs(tt-ttrue)>1e-6:
            row['visibility']='occluded' if tt<ttrue-1e-6 else 'ambiguous'
            data[i,key]=row;stats[(view['kind'],view['split'],kind,row['visibility'])]+=1;continue
        if kind=='material_centroid':
            q=np.floor(xy)+.5
            # Source-certified exact triangle at the quantized pixel, not just
            # same-colored or neighboring native geometry.
            good,_=pixel_support(q[None],hit>=0,owner_map=hit,expected_owner=int(tid))
            if good[0]:row.update(visibility='visible',xy=q,sigma_px=.5)
            else:row['visibility']='ambiguous'
        else:
            # Source actual boundary edge. Find nearest observed owned pixel
            # center in fixed 3x3 neighbourhood, with a non-owned cardinal
            # neighbour. No hidden-boundary inventing or adaptive search.
            cand=[];x0,y0=np.floor(xy).astype(int)
            for y in range(max(1,y0-1),min(H-1,y0+2)):
              for x in range(max(1,x0-1),min(W-1,x0+2)):
                if raster_good[y,x] and not all(raster_good[y+dy,x+dx] for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]):
                  q=np.array([x+.5,y+.5]);cand.append((float(np.linalg.norm(q-xy)),y,x,q))
            if cand:
              dist,yy,xx,q=min(cand,key=lambda z:z[:3])
              if dist<=1.25:
                ends=cam(rail_ends[i-len(marks)])[:,:2];delta=ends[1]-ends[0];length=np.linalg.norm(delta)
                # Explicit 2D tangent from true projected material edge (oracle
                # station orientation), with consistent edge order.
                if length>1e-7:
                    n=np.array([-delta[1],delta[0]])/length
                    row.update(visibility='visible',xy=q,sigma_px=.75,image_normal=n)
            if row['visibility']!='visible':row['visibility']='ambiguous'
        data[i,key]=row
        stats[(view['kind'],view['split'],kind,row['visibility'])]+=1
    # Solver only sees this copied declared camera/observation roster, not true
    # XYZ, barycentric/native faces, source camera rays or held rows.
    results={}
    summary=[]
    max_fd=0.;max_proj=0.;max_ray=0.
    for kind in ['ortho','persp']:
      train=[k for k,v in cameras.items() if v['kind']==kind and v['split']=='train']
      held=[k for k,v in cameras.items() if v['kind']==kind and v['split']=='held']
      for i,typ in enumerate(point_type):
        obs=[{n:v for n,v in data[i,k].items() if n in ('view_id','camera','visibility','xy','sigma_px')} for k in train]
        result=triangulate_track(obs,**GATES)
        assert 'xyz' not in result or result['status']=='accepted'
        results[kind,i]=result
        s={'kind':kind,'type':typ,'status':result['status'],'reason':result['reason'],'visible':result['visible_count']}
        if result['status']=='accepted':
            q=np.array(result['xyz'])
            s.update(true_error_mm=float(np.linalg.norm(q-testpoints[i])*1000),weighted_rms_px=result['weighted_rms_px'],
                condition=result['data_condition'],uncertainty_axis_max_mm=max(result['nominal_std_world'])*1000,
                held_true_projection_errors_px=[float(np.linalg.norm(cameras[k]['cam'](q[None])[0,:2]-cameras[k]['world_proj'][i,:2]))
                   for k in held if data[i,k]['visibility']=='visible'])
            for k in train:
                row=data[i,k]
                if row['visibility']!='visible':continue
                cam=row['camera'];qp,J,n=projection_jacobian(cam,q)
                max_proj=max(max_proj,float(np.max(np.abs(np.r_[qp,n]-cam(q[None])[0]))))
                o,d=pixel_ray(cam,qp);max_ray=max(max_ray,float(np.linalg.norm(np.cross(q-o,d))))
                if typ=='material_boundary_midpoint':
                    rr=residual_row(cam,q,row['xy'],np.eye(3),visibility='visible',image_normal=row['image_normal'])
                    h=1e-7
                    fd=np.array([(row['image_normal']@(cam((q+np.eye(3)[m]*h)[None])[0,:2]-cam((q-np.eye(3)[m]*h)[None])[0,:2]))/(2*h) for m in range(3)])
                    max_fd=max(max_fd,float(np.max(np.abs(rr['jacobian'][0]-fd))))
        summary.append(s)
    # Integrate one actual source-observed material boundary station with the
    # existing local solver, without building or modifying a role mesh. Pick
    # deterministic first accepted >=3-view boundary track per modality.
    local=[]
    for kind in ['ortho','persp']:
      train=[k for k,v in cameras.items() if v['kind']==kind and v['split']=='train']
      eligible=[i for i in range(len(marks),len(testpoints))
          if results[kind,i]['status']=='accepted' and results[kind,i]['visible_count']>=3]
      if not eligible:
          local.append({'kind':kind,'status':'not_qualified','reason':'no accepted three-view material boundary station'});continue
      i=eligible[0];v=[data[i,k] for k in train if data[i,k]['visibility']=='visible']
      seed=triangulate_track([{k:w for k,w in ob.items() if k!='image_normal'} for ob in v[:2]],**GATES)
      if seed['status']!='accepted':
          local.append({'kind':kind,'status':'not_qualified','reason':'first two real views unobservable'});continue
      q=np.array(seed['xyz']);rr=[]
      for k,x in enumerate(v):
          rr.append(residual_row(x['camera'],q,x['xy'],np.eye(3),visibility='visible',
              image_normal=x['image_normal'] if k>=2 else None))
      try:
          dx=fit_handle_system(rr,lower=-np.full(3,.008),upper=np.full(3,.008),pixel_transition=2.,max_condition=30.)
      except ValueError as e:
          local.append({'kind':kind,'status':'not_qualified','reason':str(e)});continue
      # Same actual source signed edge residual rows, recomputed exact non-linear
      # projection after edit. Late observations are part of this local test,
      # not a held gate. Native geometry is unchanged.
      before=np.concatenate([x['delta'] for x in rr])
      after=np.concatenate([residual_row(x['camera'],q+dx,x['xy'],np.eye(3),visibility='visible',
              image_normal=x['image_normal'] if k>=2 else None)['delta'] for k,x in enumerate(v)])
      local.append({'kind':kind,'status':'tested','visible_views':len(v),'before_rms_px':float(np.sqrt(np.mean(before**2))),
          'after_rms_px':float(np.sqrt(np.mean(after**2))),'before_true_error_mm':float(np.linalg.norm(q-testpoints[i])*1000),
          'after_true_error_mm':float(np.linalg.norm(q+dx-testpoints[i])*1000),'step_mm':float(np.linalg.norm(dx)*1000)})
    def aggregate(kind,typ):
      ss=[s for s in summary if s['kind']==kind and s['type']==typ];yes=[s for s in ss if s['status']=='accepted']
      stat=lambda x:dict(count=len(x),rms=float(np.sqrt(np.mean(np.asarray(x)**2))),p95=float(np.percentile(x,95)),max=float(max(x))) if x else dict(count=0,rms=None,p95=None,max=None)
      return {'roster':len(ss),'accepted':len(yes),'reject_reasons':dict(collections.Counter(s['reason'] for s in ss if s['status']!='accepted')),
        'true_error_mm':stat([s['true_error_mm'] for s in yes]),'training_reprojection_px':stat([s['weighted_rms_px'] for s in yes]),
        'held_projection_error_px':stat([u for s in yes for u in s['held_true_projection_errors_px']]),
        'condition':stat([s['condition'] for s in yes]),'nominal_max_axis_std_mm':stat([s['uncertainty_axis_max_mm'] for s in yes])}
    agg={k:{t:aggregate(k,t) for t in set(point_type)} for k in ('ortho','persp')}
    # Demonstrate actual one-view abstention with an existing qualified real
    # marker, not fake data or a duplicated ray given zero visibility.
    actual_one_view=None
    for i in range(len(marks)):
       ob=[data[i,k] for k in cameras if cameras[k]['kind']=='ortho' and cameras[k]['split']=='train']
       vv=[x for x in ob if x['visibility']=='visible']
       if vv:
          actual_one_view=triangulate_track(vv[:1],**GATES)
          assert actual_one_view['reason']=='insufficient_visible_views' and 'xyz' not in actual_one_view
          break
    assert actual_one_view is not None
    # Actual image comparison board: source component and context rendered
    # normally, native observed support vs predicted projected markers.
    cols=['ortho-train-1','ortho-train-3','persp-train-1','persp-held-0']
    S=380;gap=12;W=gap+4*(S+gap);H=S+116
    im=Image.new('RGB',(W,H),'#f4f2ed');draw=ImageDraw.Draw(im)
    font='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
    title=ImageFont.truetype(font,24);txt=ImageFont.truetype(font,16)
    draw.text((gap,7),'Actual CC0 GirlA ear | visible source-assisted material tracks',font=title,fill='#253b4d')
    draw.text((gap,39),'Orange = qualified source pixel center; cyan = estimated projection; gray absent = unqualified/occluded. No mesh edit.',font=txt,fill='#354e60')
    for j,k in enumerate(cols):
        v=cameras[k];cam,hit=v['cam'],v['hit'];src=Image.fromarray(clay(P,F,hit,cam)).resize((S,S),Image.Resampling.LANCZOS)
        d=ImageDraw.Draw(src);factor=S/SIZE[0]
        nvisible=0;nreconstructed=0
        for i in range(len(marks)):
          row=data[i,k]
          if row['visibility']!='visible':continue
          nvisible+=1;x,y=row['xy']*factor
          d.ellipse((x-2.7,y-2.7,x+2.7,y+2.7),outline='#f98024',width=2)
          fit=results[v['kind'],i]
          if fit['status']=='accepted':
            nreconstructed+=1;p=cam(np.array([fit['xyz']]))[0,:2]*factor
            d.ellipse((p[0]-1.6,p[1]-1.6,p[0]+1.6,p[1]+1.6),fill='#00c7db')
        x=gap+j*(S+gap);y=68
        draw.text((x,y),f"{v['kind']} {cam.yaw:+g}/{cam.pitch:+g}° | {v['split']}",font=txt,fill='#253b4d')
        im.paste(src,(x,y+23));draw.text((x,y+S+28),f'{nvisible} observed / {nreconstructed} reconstructed projection',font=txt,fill='#354e60')
    im.save(a.out/'actual-native-calibrated-measurement.jpg',quality=94,subsampling=0,optimize=True)
    report={'schema':'calibrated-measurements-native-engineering-v1','source':{'sha256':SOURCE,
        'creator':'Kutsushita','catalog':'https://hub.vroid.com/en/characters/5271108759876567944/models/6364672505953706157',
        'license':'CC0 1.0 catalog, embedded modification/commercial/redistribution allowance previously verified',
        'whole_native_triangles':len(F),'selected_native_shell_triangles':len(tids),'shell_first_kemomimi_combined_face':0,
        'source_native_boundary_edges':len(boundary),'source_shell_positional_weld_quantum_m':1e-7},
        'source_assisted_material_id_and_visibility':True,'true_source_geometry_in_solver':False,'source_truth_camera_gauge':True,
        'marker_roster_counts':dict(collections.Counter(point_type)),
        'training_cameras':TRAIN,'held_elevated_cameras':HELD,'size_px':SIZE,'span_m':SPAN,'perspective_distance_m':DISTANCE,
        'gates':GATES,'source_pixel_sigma_px':{'material_centroid':.5,'material_boundary_midpoint':.75},
        'observation_roster_counts':[dict(kind=k[0],split=k[1],station_type=k[2],visibility=k[3],count=v) for k,v in sorted(stats.items())],
        'aggregate':agg,'actual_local_existing_solver_readback':local,
        'renderer_project_near_max_delta':max_proj,'ray_incidence_max_world_m':max_ray,'actual_signed_normal_jacobian_max_fd_px_per_m':max_fd,
        'actual_one_visible_view_abstention':actual_one_view['reason'],
        'board_sha256':SHA(a.out/'actual-native-calibrated-measurement.jpg'),
        'helper_sha256':{k:SHA(a.repo/k) for k in ('base/qa/render_views.py','base/qa/posed_glb.py','base/fit/rest_handles.py')},
        'adapter_sha256':SHA(HERE.parent/'fit/calibrated_measurements.py'),
        'limitations':['Known native source geometry supplies oracle material identity/visibility and camera gauge, not automatic image annotations.',
          'A quantized pixel-center annotation only on actual native source support; not independently human measured, not new-model reconstruction.',
          'Boundary normals from the same actual projected semantic material edge, not arbitrary pixel-edge correspondence.',
          'Uncertainty is conditional on exact camera/identity and chosen pixel sigma; no confidence about source drift or unmodeled camera.',
          'No source native geometry distributed, no mesh modification, no skin/contact/whole-character or art gate.']}
    assert max_proj<1e-10 and max_ray<1e-11 and max_fd<1e-4
    (a.out/'native-calibrated-measurement-receipt.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'aggregate':agg,'local':local,'board':report['board_sha256'],
         'projection_delta':max_proj,'ray_incidence_m':max_ray,'signed_fd':max_fd,
         'receipt_sha256':SHA(a.out/'native-calibrated-measurement-receipt.json')},indent=2,allow_nan=False))
if __name__=='__main__':main()
