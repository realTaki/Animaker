import os
import json, pathlib, hashlib, sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
R=Path(os.environ['ANIMAKE_REPO'])
sys.path.insert(0,str(R))
from base.qa.posed_glb import PosedGLB
from base.qa.render_views import Camera
from base.fit.calibrated_measurements import projection_jacobian
A=Path(__file__).parent
r=json.loads((A/'result.json').read_text()); d=json.loads((A/'observations.json').read_text()); fs=d['roster']; W=Path(os.environ['ANIMAKE_WILLOW_ROLE_RUN'])
G=W/'willow-r2-v4c.glb'; S=W/'new-hair-meshes-v4c.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
N=PosedGLB(G); M=next(x for x in json.loads(S.read_text()) if x['name']=='Cheek curl | viewer-right flared hook')
name='Willow hair v2 | '+M['name']+'/0'
q=next(x for x in N.parts() if x.name==name)
P=np.asarray(M['positions'],np.float32).astype(float); F=np.asarray(M['indices'],int)
assert np.array_equal(q.triangles,F)
# Posed native world uses same float32 positions with one head skin, numeric exact pose support readback.
assert q.points.shape==P.shape
err=np.linalg.norm(q.points-P,axis=1)
L=M['railVertexIDs']['left'][-1]; Rr=M['railVertexIDs']['right'][-1]
assert M['railStations'][-1]==1.0
ids=list(range(L,L+8))+[len(P)-1]
assert Rr==L+4 and max(ids)<len(P)
assert np.all(np.array(M['uv'])[ids,1]==1)
native=q.points[ids]; mid=(q.points[L]+q.points[Rr])/2
rows=[]
for f in fs:
 c=r['cameras'][str(f)]; cam=Camera(c['target_m'],c['picture_height_m'],yaw=c['yaw_deg'],pitch=c['pitch_deg'],size=(720,560))
 pix=projection_jacobian(cam,native)[0]; p=projection_jacobian(cam,mid)[0]; source=np.array(d['points'][str(f)]['hair_tip']); actual=np.linalg.norm(source-p)
 est=projection_jacobian(cam,np.array(r['tip_nominal']['xyz']))[0]
 rows.append({'frame':f,'yaw_deg':c['yaw_deg'],'role':'held_tip' if f in [299,319] else 'tip_fit','tip_observed_px':source.tolist(),'source_estimate_px':est.tolist(),'source_estimate_error_px':float(np.linalg.norm(est-source)),'native_terminal_edge_midpoint_px':p.tolist(),'native_terminal_edge_midpoint_error_px':float(actual),'native_terminal_projected_box_px':[pix.min(axis=0).tolist(),pix.max(axis=0).tolist()],'native_nearest_terminal_vertex_error_px':float(np.linalg.norm(pix-source,axis=1).min())})
pp=r['near_pupil_world_gauge_m']; mpp=r['conditional_m_per_front_px']; interocular=(d['camera_assumptions']['physical_gauge']['sheet_front_pupils_x'][1]-d['camera_assumptions']['physical_gauge']['sheet_front_pupils_x'][0])*d['camera_assumptions']['physical_gauge']['sheet_m_per_px']
z=r['tip_nominal']['xyz'][2]; zall=[s['band']['box_world_m'][2] for s in r['camera_sensitivity'] if s['band']['status']=='feasible']; b=[min(q[0] for q in zall),max(q[1] for q in zall)]
# Deliberate sensitivity only: ±5% scale and ±10mm world eye-Z translation are not observed bounds.
scenarios=[p[2] if False else pp[2]+zshift+(v-pp[2])*scale for v in b for zshift in [-.01,.01] for scale in [.95,1.05]]
receipt={'scope':'Actual V4c native GLB part readback terminal rail station1; geometric association to source curl tip is semantic, not known homologous mesh vertex; report physical terminal ring/edge midpoint and all terminal vertices, not arbitrary nearest among full mesh. Conditional eye alignment, no independent source camera truth. Source estimate not a native geometry edit.','native_sha256':sha(G),'original_mesh_json_sha256':sha(S),'native_name':name,'native_triangles':len(F),'native_vertices':len(P),'indices_exact':bool(np.array_equal(q.triangles,F)),'native_world_rest_vs_stored_float32_max_mm':float(err.max()*1000),'terminal_vertex_ids':ids,'terminal_edge_vertex_ids':[L,Rr],'terminal_edge_midpoint_world_m':mid.tolist(),'terminal_ring_world_minmax_m':[native.min(axis=0).tolist(),native.max(axis=0).tolist()],'terminal_edge_vs_spatial_rail_midpoint_mm':float(np.linalg.norm(mid-np.array(r['authored_inferred_tip_diagnostic']['center_world_m']))*1000),'interocular_gauge_m':interocular,'relative_tip_depth_eye_distance_units':(z-pp[2])/interocular,'prior_tip_depth_eye_distance_units':(mid[2]-pp[2])/interocular,'union_conditional_camera_bands_z_m':b,'sensitivity_scenario':{'scale_multiplier':[.95,1.05],'eye_z_shift_m':[-.01,.01],'conditional_union_z_m':[min(scenarios),max(scenarios)],'scope':'Assumed ±5% scale, ±10mm eye-depth origin sensitivity, not empirical CI or guaranteed bounds; no direct source metric control.'},'rows':rows}
(A/'native-terminal-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
# Actual original frame annotations with held data visually distinguishable. Two columns of small legible rows.
fontfile='/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf'
def font(s):
 try:return ImageFont.truetype(fontfile,s)
 except:return ImageFont.load_default(size=s)
tilew,tileh=410,260; margin=24; xgap=6; top=106; board=Image.new('RGB',(margin*2+4*tilew+3*xgap,top+2*tileh+88),(249,249,246)); D=ImageDraw.Draw(board)
D.text((margin,12),'Willow actual video: one visible ear-lock tip, source-only camera qualification',font=font(31),fill='#19232c')
D.text((margin,49),'Cyan face calibration  ·  orange unseen-by-fit ear check  ·  red source tip  ·  green estimated tip  ·  magenta old native terminal',font=font(19),fill='#33434a')
D.text((margin,77),'Fit yaw + per-view scale from face only. Point estimate uses 5 frames; two marked HOLDOUT tip positions. Images are existing source, no generated render.',font=font(17),fill='#34444c')
colors={'camera_anchor':'#00a3c4','camera_fit':'#00a3c4','camera_check':'#f29a19','target':'#e6332e'}
for i,row in enumerate(rows):
 f=row['frame']; tx=margin+(i%4)*(tilew+xgap);ty=top+(i//4)*tileh
 source=Image.open(A/f'f{f}.png').convert('RGB'); crop=(0,224,560,510); cropim=source.crop(crop); cropim=cropim.resize((tilew,208))
 board.paste(cropim,(tx,ty+29)); sd=ImageDraw.Draw(board); sx=tilew/560; sy=208/(510-224)
 def pt(p): return tx+(p[0]-crop[0])*sx,ty+29+(p[1]-crop[1])*sy
 def cross(p,col,r=5):
  x,y=pt(p);sd.line((x-r,y,x+r,y),fill=col,width=2);sd.line((x,y-r,x,y+r),fill=col,width=2)
 for lab,p in d['points'][str(f)].items():
  if p is None:continue
  cross(p,colors[d['labels'][lab]['kind']],6 if lab=='hair_tip' else 3)
 a=pt(row['tip_observed_px']);b1=pt(row['source_estimate_px']);b0=pt(row['native_terminal_edge_midpoint_px'])
 sd.line((*a,*b0),fill='#cc30aa',width=2);sd.ellipse((b0[0]-4,b0[1]-4,b0[0]+4,b0[1]+4),outline='#b615a3',width=3)
 sd.ellipse((b1[0]-5,b1[1]-5,b1[0]+5,b1[1]+5),outline='#16ac38',width=3)
 sd.rectangle((tx,ty,tx+tilew,ty+28),fill='#314f55' if row['role']=='held_tip' else '#e1e7e7')
 sd.text((tx+6,ty+4),f"f{f}  {row['yaw_deg']:.1f}°  {'HOLDOUT' if row['role']=='held_tip' else 'tip fit'}",font=font(17),fill='white' if row['role']=='held_tip' else '#152b2d')
 sd.text((tx+5,ty+239),f"estimate {row['source_estimate_error_px']:.1f}px | old real mesh {row['native_terminal_edge_midpoint_error_px']:.1f}px",font=font(16),fill='#2d3338')
# summary in empty eighth cell
tx=margin+3*(tilew+xgap);ty=top+tileh
D.rectangle((tx,ty,tx+tilew,ty+tileh-8),fill='#ecf3ef')
lines=['Conditional observation, not 3D truth', 'Face fit 1.12 px RMS', 'Ear check ≤3.33 px; angle 0–91.3°', 'Tip train RMS 3.07 px', 'Held tip 5.28 / 1.09 px', 'Role eye-depth gauge:', 'old native terminal +28.3 mm', 'source estimate −36.7 mm', 'Helix omission: tip gate fails (8.25 px).', 'Root/hidden rail: unknown.']
for i,l in enumerate(lines):D.text((tx+12,ty+9+i*23),l,font=font(19 if i==0 else 17),fill='#284940' if i==0 else '#30494a')
D.text((margin,top+tileh*2+14),'Source-relative gauge only: Z posterior is negative. ±8px conditional fixed-camera interval: Z −41.25…−31.49mm.',font=font(20),fill='#25343a')
D.text((margin,top+tileh*2+43),'No camera truth, no complete lock shape, no geometry change. Prior tip association checked with actual native terminal station and rest mesh.',font=font(18),fill='#25343a')
board.save(A/'actual-source-tip-comparison.jpg',quality=95)
print(json.dumps(receipt,indent=2)[:2400])
