from pathlib import Path
import sys,json,hashlib
from collections import Counter
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(D/'frozen-kit/base/qa'));sys.path.insert(0,str(D/'run/v5-witness-code'))
from posed_glb import PosedGLB,join
from render_views import Camera
from crossing_witness_visibility import OpaqueOrthographicView
P=Path(__import__('os').path.expandvars('${ANIMAKE_WILLOW_CURVE_WORK}/handoff/control-table.json'));ct=json.load(open(P))
V=D/'tip/willow-v7b.glb';m=PosedGLB(V);parts=list(m.parts());P3,F3,owner=join(parts);names=[p.name for p in parts];by={p.name:p for p in parts}
H='Willow hair v2 | Cheek curl | viewer-right flared hook/0';S='Willow hair v2 | Body flank | viewer-right outer S/0';hi=names.index(H);si=names.index(S);offset=int(np.searchsorted(owner,si))
mesh=json.load(open(D/'run/new-hair-meshes-v5b.json'));ms=next(p for p in mesh if p['name']=='Body flank | viewer-right outer S');mh=next(p for p in mesh if p['name']=='Cheek curl | viewer-right flared hook')
s=np.array(ms['railStations']);t=np.array(mh['railStations']);sring=by[S].points[:len(s)*8].reshape(-1,8,3);h=by[H].points[:len(t)*8].reshape(-1,8,3);q=h[:,2].copy();q[-1]=(h[-1,0]+h[-1,4])/2
tt=np.linspace(.69,1,81);guide=np.stack([np.interp(tt,t,q[:,i])for i in range(3)],axis=-1)
# Owner native param chart at actual face vertices, used solely for local observed ordering constraints.
st=np.r_[np.repeat(s,8),0.,1.];assert len(st)==len(by[S].points)
obs=ct['local_terminal_guide']['observed_polyline_by_frame'];fnt=lambda n:ImageFont.load_default(size=n)
board=Image.new('RGB',(4*410,2*430+70),'#f7f4ee');dr=ImageDraw.Draw(board);dr.text((10,5),'Actual source-visible neighbor ordering vs native outer-S owner',font=fnt(24),fill='#203648');dr.text((10,38),'Orange = traced source hook arc. Native blocker hit samples magenta, unchanged native outer-S rails cyan/blue. Not a source material-ID map.',font=fnt(14),fill='#203648')
result={}
for j,f in enumerate(ct['train']):
 c=ct['cameras'][str(f)];cam=Camera(c['target_m'],c['picture_height_m'],c['yaw_deg'],c['pitch_deg'],size=(c['pixels'][1],c['pixels'][0]));w=OpaqueOrthographicView(P3,F3,owner,cam,np.array([not p.two_sided for p in parts])[owner],cover_margin_m=.00025)
 blocked=[]
 for i,x in enumerate(cam(guide)):
  key=tuple(np.floor(x[:2]/w.tile).astype(int));ids=w.bins.get(key,np.empty(0,int))
  if not len(ids):continue
  bary=w.bary(ids,x);mask=(bary>=-1e-8).all(1)&(w.min[ids]<=x[:2]+1e-8).all(1)&(w.max[ids]>=x[:2]-1e-8).all(1);ids=ids[mask];bary=bary[mask]
  if not len(ids):continue
  z=np.einsum('ij,ij->i',bary,w.tr[ids,:,2]);k=z.argmax();gap=z[k]-x[2]
  if owner[ids[k]]!=si or gap<=.00025:continue
  iLocal=int(ids[k]-offset);face=by[S].triangles[iLocal];weights=bary[k];actual=(by[S].points[face]*weights[:,None]).sum(0)
  blocked.append({'hook_t':float(tt[i]),'hook_world_m':guide[i].tolist(),'projected_px':x[:2].tolist(),'gap_mm':float(gap*1000),'outerS_face_id':iLocal,'outerS_local_vertex_ids':face.tolist(),'outerS_bary':weights.tolist(),'outerS_station':float(st[face]@weights),'outerS_world_m':actual.tolist()})
 result[str(f)]={'role':'train','n':len(blocked),'gap_mm_range':[min(x['gap_mm']for x in blocked),max(x['gap_mm']for x in blocked)],'outerS_station_range':[min(x['outerS_station']for x in blocked),max(x['outerS_station']for x in blocked)],'observations':blocked}
 # Side contour native rail overlay, use only visible station up to .33.
 im=Image.open(__import__('os').path.expandvars('${ANIMAKE_WILLOW_TIP_WORK}/f%d.png')%f).convert('RGB');p0=ImageDraw.Draw(im)
 path=np.asarray(obs[str(f)]);p0.line([tuple(v)for v in path],fill='orange',width=3)
 for col,colc in [(0,'cyan'),(4,'#2075ec')]:
  pp=cam(sring[s<=.40,col,:])[:,:2];p0.line([tuple(v)for v in pp],fill=colc,width=2)
  for v in pp:p0.ellipse((v[0]-1.5,v[1]-1.5,v[0]+1.5,v[1]+1.5),fill=colc)
 for z in blocked[::3]:
  x,y=z['projected_px'];p0.ellipse((x-2,y-2,x+2,y+2),fill='#f22d89')
 allx=np.r_[path[:,0],cam(sring[s<=.30].reshape(-1,3))[:,0]];cx=float(np.median(allx));xmin=max(0,int(cx-125));xmax=min(560,int(cx+125))
 crop=im.crop((xmin,205,xmax,468));sc=min(410/crop.width,395/crop.height);crop=crop.resize((round(crop.width*sc),round(crop.height*sc)),Image.Resampling.LANCZOS)
 x,y=j%4*410,70+j//4*430;dr.text((x+8,y+4),f'f{f}: actual blocked arc {len(blocked)}/81 ; owner station {result[str(f)]["outerS_station_range"][0]:.3f}–{result[str(f)]["outerS_station_range"][1]:.3f}',font=fnt(12),fill='#203648');board.paste(crop,(x+(410-crop.width)//2,y+26))
 print(f,len(blocked),result[str(f)]['gap_mm_range'],result[str(f)]['outerS_station_range'])
board.save(D/'outer-order/actual-evidence-board.jpg',quality=94,subsampling=0)
out={'v7b_sha256':hashlib.sha256(V.read_bytes()).hexdigest(),'source_curve_sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'exact_owner':S,'native_blocking_site_scope':'Actual opaque exact ray intersections with source-qualified projected hook guide, training views only; no claim source material point identity. Native primary original body000 outer-S chart; native local station range for candidate ordering repair only. Source apparent ink visible in source frames, hidden material geometry not recovered.','trainingBlocked':result}
(D/'outer-order/training-blocker-native-private.json').write_text(json.dumps(out,indent=2))
