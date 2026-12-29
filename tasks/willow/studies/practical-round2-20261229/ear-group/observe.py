from pathlib import Path
import sys,json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));sys.path.insert(0,str(D/'run/v5-witness-code'))
from posed_glb import PosedGLB,join
from render_views import Camera,raster
from crossing_witness_visibility import OpaqueOrthographicView
V=D/'crescent/willow-v9.glb';m=PosedGLB(V);parts=list(m.parts());P,F,owner=join(parts);names=[p.name for p in parts];by={p.name:p for p in parts}
ct=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json')));obs=json.load(open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/observations.json')))
h='Willow hair v2 | Cheek curl | viewer-right flared hook/0';a='Willow hair v2 | Fringe | right broad overlapping sweep/0';b='Willow hair v2 | Fringe | right outer crescent/0'
nearNames=[a,b,h];sourceNames=['temple_front_blade_tip','ear_front_small_spike_tip','flared_hook_crease_free_end'];mesh=json.load(open(D/'run/new-hair-meshes-v5b.json'))
def short(n):return n.removeprefix('Willow hair v2 | ').removesuffix('/0')
term={};station={}
for n in nearNames:
 t=next(x for x in mesh if x['name']==short(n));P0=by[n].points;L=t['railVertexIDs']['left'][-1];R=t['railVertexIDs']['right'][-1];p=(P0[L]+P0[R])/2
 term[n]=p;station[n]={'left':L,'right':R,'last_native_ring':P0[L:L+8].tolist(),'tip_world_m':p.tolist(),'physical_mesh_vertices':len(P0),'physical_mesh_triangles':len(by[n].triangles),'prior_actual_front_source_traced_owner':t['source']}
stock=Image.open(D/'crescent/v9-film-stock.png').convert('RGB');frameorder=[int(f)for f in ct['cameras']]
colors=[(33,207,216),(252,151,41),(100,214,111)];fnt=lambda n:ImageFont.load_default(size=n)
W,H=418,300;board=Image.new('RGB',(4*W,70+2*(2*H+40)),(247,244,238));draw=ImageDraw.Draw(board);draw.text((9,6),'Willow actual source semantics and current native ear-group owner IDs',font=fnt(24),fill='#203648');draw.text((9,39),'Cyan broad blade / orange possible spike / green flared hook. Native masks from actual opaque triangle owner; crosses = source observations, rings = native physical tip.',font=fnt(14),fill='#203648')
result=[]
for j,f in enumerate(frameorder):
 c0=ct['cameras'][str(f)];c=Camera(c0['target_m'],c0['picture_height_m'],c0['yaw_deg'],c0['pitch_deg'],size=(c0['pixels'][1],c0['pixels'][0]));hit,_,_=raster(c(P),F,c.size,np.array([not q.two_sided for q in parts])[owner]);own=owner[np.maximum(hit,0)]
 source=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/f%d.png')%f).convert('RGB');old=stock.crop((j%4*560,j//4*720,j%4*560+560,j//4*720+720))
 a0=np.asarray(old).copy()
 # Native visible selected owner actual overlay; preserve context.
 for n,col in zip(nearNames,colors):
  z=(hit>=0)&(own==names.index(n));a0[z]=(a0[z]*.4+np.asarray(col)*.6).astype('uint8')
 old=Image.fromarray(a0);d0=ImageDraw.Draw(source);d1=ImageDraw.Draw(old)
 rows=[];croppts=[]
 for n,sn,col in zip(nearNames,sourceNames,colors):
  rec=obs['positions'][str(f)].get(sn)
  if n==h:rec=ct['local_terminal_guide']['observed_polyline_by_frame'][str(f)][-1]
  pt=c(term[n][None])[0,:2];row={'native_owner':n,'semantic_source':sn,'source_observed_px':rec,'native_terminal_px':pt.tolist(),'native_visible_owner_pixels':int(((hit>=0)&(own==names.index(n))).sum()),'error_px':float(np.linalg.norm(pt-rec))if rec is not None else None}
  if rec is not None:
   x,y=rec;d0.line((x-5,y,x+5,y),fill=col,width=3);d0.line((x,y-5,x,y+5),fill=col,width=3);d1.line((x-3,y,x+3,y),fill=col,width=2);d1.line((x,y-3,x,y+3),fill=col,width=2);croppts.append(np.asarray(rec))
  x,y=pt;d1.ellipse((x-5,y-5,x+5,y+5),outline=col,width=3);croppts.append(pt);rows.append(row)
 ra=np.array(croppts);x0=max(0,int(ra[:,0].min())-30);x1=min(560,int(ra[:,0].max())+15);y0=240;y1=433
 X=(j%4)*W;Y=70+(j//4)*(2*H+40);draw.text((X+5,Y+3),f'f{f} {c.yaw:.1f} deg | '+('held previously'if f in ct['held_tip_curve_and_mark_frames']else'fit previously'),font=fnt(14),fill='#203648')
 for i,im in enumerate([source,old]):
  crop=im.crop((x0,y0,x1,y1));sc=min(W/crop.width,H/crop.height);crop=crop.resize((round(crop.width*sc),round(crop.height*sc)),Image.Resampling.LANCZOS);board.paste(crop,(X+(W-crop.width)//2,Y+25+i*H))
 result.append({'frame':f,'owners':rows})
board.save(D/'ear-group/native-source-identification-board.jpg',quality=94,subsampling=0)
out={'native_sha256':hashlib.sha256(V.read_bytes()).hexdigest(),'actual_native_candidate_owner_names':station,'source_scope':'Candidate semantic association only: actual local current native physical ring midpoint and CUA-free opaque rendered owner overlay against source marks. Native ids established from authored source chart and actual topology, image appearance still to review; does not assert material 3D correspondence. Unknown small-spike front source frame239 remains null.','actual_source_frames':result}
(D/'ear-group/observation-native.json').write_text(json.dumps(out,indent=2))
for q in result:
 print(q['frame'],[(r['native_owner'].split(' | ')[-1],None if r['error_px']is None else round(r['error_px'],1),r['native_visible_owner_pixels'])for r in q['owners']])
