"""Held measurement acquisition only: actual source visibility and sanitized oracle controls, no source elbow/upper/lower target arrays returned."""
from qualify_interval import *
from scout import visible
from crossing_witness_visibility import OpaqueOrthographicView
from posed_glb import join
from source_frame_qualification import frame,proper,roll
def main():
 g=PosedGLB(SRC);ids={n.get('name'):i for i,n in enumerate(g.nodes)};arm=[ids[x]for x in ('upperarm_l','lowerarm_l','hand_l')];lw=[frame(np.array(g.nodes[i]['translation']),np.array([1.,0.,0.]))for i in arm[1:]];s=json.loads((E/'source-qualification.json').read_text());mark=s['chosen_marker'];assert mark['owner']=='Coat/0' and mark['actual_raw_row']==30244;cam=Camera((.22,1.17,.09),.85,180,15,size=(640,640));scope=[];t=time.monotonic()
 for ph in HELD:
    tm=float(np.float32(ph*g.clip_length(CLIP)));mv=g._at_time(CLIP,tm);w=g.world(moved=mv);a,e,h=[w[i][:3,3]for i in arm];axis=unit(h-a);u=unit(e-a-axis*((e-a)@axis));n=unit(np.cross(u,axis));rolls=[]
    for k,i in enumerate(arm[:2]):
       f=frame((e-a)if k==0 else (h-e),n);rolls.append(roll(f.T@proper(w[i])@lw[k]))
    parts=g.parts(clip=CLIP,time=tm);pv,pf,owner=join(parts);one=np.concatenate([np.full(len(x.triangles),not x.two_sided,bool)for x in parts]);oid=next(i for i,p in enumerate(parts)if p.name==mark['owner']);point=parts[oid].points[mark['actual_raw_row']];z=cam(point[None])[0];v=OpaqueOrthographicView(pv,pf,owner,cam,one);vi=visible(v,z,oid);sig=float(np.linalg.norm(np.cross(axis,point-a)@cam.axes[:2].T)*640/.85*np.pi/180);cond=float(abs(axis@cam.axes[2]));qualified=vi and sig>=.25 and cond>=.20
    scope.append({'phase':ph,'time':float(tm),'oracle_shoulder_world':a.tolist(),'oracle_wrist_world':h.tolist(),'oracle_wrist_world_rotation':proper(w[arm[2]]).tolist(),'oracle_clavicle_world_rotation':proper(w[g.parent[arm[0]]]).tolist(),'oracle_segment_roll_rad':rolls,'actual_common_nonarm_channel_values':[{'node':int(k[0]),'path':k[1],'v':v.tolist()}for k,v in sorted(mv.items())if k[0]not in arm],'actual_marker_visible':vi,'actual_marker_projection_minor_major':cond,'actual_marker_projection_sensitivity_px_per_deg':sig,'qualified_marker':qualified,'observed_rounded_pixel_center_xy':(np.floor(z[:2])+.5).tolist()if qualified else None})
    print(ph,qualified,cond,sig,flush=True)
    if time.monotonic()-t>45:raise RuntimeError('held acquisition timeout')
 out={'scope':'true source fixed marker exact opaque visibility, quantized actual observed projection one source material point only; oracle known shoulder, wrist position/orientation, clavicle and two scalar plane-relative segment rolls; no true elbow input or full upper/lower orientation','rows':scope,'elapsed_s':time.monotonic()-t}
 (D/'private-held-controls.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
