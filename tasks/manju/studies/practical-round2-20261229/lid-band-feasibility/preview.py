"""Actual neutral native rings + prospective fixed chart controls; no candidate shape exists."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).parent;sys.path.insert(0,__import__('os').path.expandvars('${ANIMAKE_REPO}'))
from base.qa.posed_glb import PosedGLB
from base.qa.render_views import Camera
from geom import cross
A=PosedGLB(__import__('os').path.expandvars('${ANIMAKE_MANJU_INDEPENDENT_LID_WORK}/candidate.glb'));s={n:p for _,_,n,p in A.surfaces()};p=s['head/0'];raw=A.array(p['attributes']['POSITION']);F=A.triangles('head/0',p);Q,inv=np.unique(raw,axis=0,return_inverse=True);G=inv[F]
b=json.loads((D/'private-band.json').read_text());cp=json.loads((D/'private-chart.json').read_text());lp=json.loads((D/'feasibility-diagnostic.json').read_text());pre=json.loads((D/'preflight.json').read_text());ac=np.load(__import__('os').path.expandvars('${ANIMAKE_MANJU_MARKER_WORK}/acquisition.npz'))
data={};details=[]
for side in ('R','L'):
 a=b[side];rr=np.asarray(a['skin_welded_paired_rows']);w=np.asarray(a['arc_weight']);dy=np.asarray(a['rim_dy_mm']);axes=np.asarray(cp[side]['axes']);C=np.asarray(cp[side]['center']);qc=(Q-C)@axes.T*1000;R=qc[rr];P0=R[0,:,:2];P1=P0.copy();P1[:,1]+=dy
 T0=np.roll(P0,-1,axis=0)-np.roll(P0,1,axis=0);T1=np.roll(P1,-1,axis=0)-np.roll(P1,1,axis=0);T0/=np.linalg.norm(T0,axis=1)[:,None];T1/=np.linalg.norm(T1,axis=1)[:,None];ang=np.arctan2(T0[:,0]*T1[:,1]-T0[:,1]*T1[:,0],np.sum(T0*T1,axis=1))*w
 rot=np.stack((np.stack((np.cos(ang),-np.sin(ang)),axis=1),np.stack((np.sin(ang),np.cos(ang)),axis=1)),axis=1)
 dx=np.zeros((5,36,2));dx[0]=P1-P0
 for k in (1,2):dx[k]=P1+np.einsum('ijk,ik->ij',rot,R[k,:,:2]-P0)-R[k,:,:2]
 dl=np.linalg.norm(R[3]-R[4],axis=1);lam=dl/(dl+np.linalg.norm(R[2]-R[3],axis=1));dx[3]=lam[:,None]*dx[2];dx[:,w==0]=0
 data[side]={'R':R,'target':R[:,:,:2]+dx,'weights':w,'rows':rr,'chart':qc}
 if side=='R':
  ids=sorted(set(x['native_head_face']for x in lp['strongest_individual_box_witnesses'])|{10346,10347,10275})
  for i in ids:
   f=G[i];old=qc[f,:2];new=old.copy();records=[]
   for v,q in enumerate(f):
    rridx=np.where(rr==q);assert len(rridx[0])==1
    k,j=int(rridx[0][0]),int(rridx[1][0]);new[v]+=dx[k,j];records.append({'native_ring':k,'paired_station':j,'actual_rim_arc_dist_to_canthus_mm':float(a['arc_distance_to_canthus_mm'][j]),'frozen_movement_weight':float(w[j]),'prospective_offset_rotation_deg':float(np.degrees(ang[j]))})
   a0=float(cross(old[1]-old[0],old[2]-old[0]));a1=float(cross(new[1]-new[0],new[2]-new[0]));details.append({'native_head_face':i,'actual_neutral_chart_signed_double_area_mm2':a0,'prospective_fixed_xy_chart_signed_double_area_mm2':a1,'chart_sign_reversal':a0*a1<0,'actual_paired_station_context':records})
(D/'witness-region.json').write_text(json.dumps({'scope':'Actual native faces, original chart coordinates projected, proposed tangent controls only, no solved 3D geometry.','right_infeasible_witness_faces':details},indent=2)+'\n')
# Layout: actual neutral native stock with actual wire overlays, plus both actual projected ring charts.
img=np.asarray(Image.open(__import__('os').path.expandvars('${ANIMAKE_MANJU_INDEPENDENT_LID_WORK}/stock.png')).convert('RGB'));H=380;W=320
B=Image.new('RGB',(1500,1010),(250,249,245));dr=ImageDraw.Draw(B)
def font(n,b=False):return ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusSans-'+('Bold'if b else 'Regular')+'.otf',n)
dr.text((24,15),'Manju actual native eyelid bands · structural feasibility STOP',font=font(31,True),fill='#273b40')
dr.text((24,57),'Existing native neutral (left) and chart target controls (right); no generated candidate. Real paired rings, fixed canthi and outer anchor.',font=font(18),fill='#40575c')
colors=['#1b72ae','#62a7c8','#a0b1c1','#778e7b','#26684c']
for i,frame in enumerate([0,45]):
 x=24+i*345;y=103;C=Camera([0,1.45,0],.38,float(ac['yaw'][frame]),0,(H,W))
 rawim=Image.fromarray(img[H:2*H,i*W:(i+1)*W]);B.paste(rawim.crop((0,116,320,281)),(x,y+28));im=rawim.crop((0,116,320,281));draw=ImageDraw.Draw(im)
 for side in ('R','L'):
  rr=data[side]['rows']
  for k in range(5):
   xy=C(Q[rr[k]])[:,:2];xy[:,1]-=116;pts=[tuple(q)for q in xy];draw.line(pts+[pts[0]],fill=colors[k],width=1)
  for j in np.flatnonzero(data[side]['weights']==0):
   x1,y1=C(Q[rr[0,j][None]])[0,:2];y1-=116;draw.ellipse((x1-2,y1-2,x1+2,y1+2),fill='#f8bc42')
 for face in (10347,10275,10346):
  xy=C(Q[G[face]])[:,:2];xy[:,1]-=116;t=[tuple(v)for v in xy];draw.line(t+[t[0]],fill='#d14525',width=3)
 B.paste(im,(x,y+28));dr.text((x,y),f'Actual neutral f{frame}: physical ring wires',font=font(17,True),fill='#30474b')
# A compact actual chart, equal x/y scale, non-candidate target rim projection.
for i,side in enumerate(('R','L')):
 d=data[side];X=d['R'];T=d['target'];w=d['weights'];x=24+i*737;y=345;ww=710;hh=510
 dr.rectangle((x,y,x+ww,y+hh),fill='#ffffff',outline='#d7dedd',width=2)
 dr.text((x+14,y+9),f'{side} · actual native chart / prospective target only'+(' · LP infeasible'if side=='R'else ' · L not solved'),font=font(21,True),fill='#334950')
 ox=x+ww/2;oy=y+hh/2+18;scale=8.0
 to=lambda v:(float(ox+v[0]*scale),float(oy-v[1]*scale))
 for k in range(5):
  pts=[to(v)for v in X[k,:,:2]];dr.line(pts+[pts[0]],fill=colors[k],width=2 if k in (0,4)else 1)
 for i0 in range(36):
  a1=to(X[0,i0,:2]);b1=to(T[0,i0]);dr.line((a1,b1),fill='#d4d9d9',width=1)
 for k in range(36):
  v0=to(T[0,k]);v1=to(T[0,(k+1)%36]);dr.line((v0,v1),fill='#b82e3a',width=3)
 for k in range(36):
  px,py=to(T[0,k]);clr='#f2b73d'if w[k]==0 else '#9f354c'if w[k]==1 else '#e67e49';dr.ellipse((px-3,py-3,px+3,py+3),fill=clr)
 if side=='R':
  rr=d['rows'];qc=d['chart'];rec={}
  for f in (10347,10275,10346):
   pts=[]
   for v in G[f]:
    k,j=np.where(rr==v);pts.append(to(T[k[0],j[0]]))
   dr.line(pts+[pts[0]],fill='#da3424',width=4)
  dr.text((x+12,y+hh-39),'Red witness triangles: planned XY only, unknown normal field.',font=font(16),fill='#b03d29')
 else:dr.text((x+12,y+hh-39),'Right arm stopped; left is only measured control preview.',font=font(16),fill='#506167')
dr.text((770,112),'Actual R infeasible certificate',font=font(22,True),fill='#933829')
dr.text((770,148),'Face 10347, weight 1: required 0.429892',font=font(18),fill='#334950')
dr.text((770,177),'Maximum with any allowed z: 0.186160',font=font(18),fill='#334950')
dr.text((770,206),'Orientation must fail by ≥0.243732; depth alone feasible.',font=font(17,True),fill='#933829')
dr.text((770,246),'Blue native aperture; green outer R4; gold fixed canthi.',font=font(16),fill='#334950')
dr.text((770,273),'Red path only target chart trace, not generated mesh.',font=font(16),fill='#334950')
dr.text((24,880),'Actual structure: 36 × 5 native loops, 72T per inter-ring band; original prior failure and fringe faces all fixed.',font=font(19,True),fill='#244f43')
dr.text((24,917),'Frozen same-A,b LP combined infeasible: minimum slack .324315; orientation only .243732; depth only 0.',font=font(18,True),fill='#933829')
dr.text((24,953),'A distinct canthus / lid patch topology or tangential degrees of freedom is needed; no extra fit or new GLB exported.',font=font(17),fill='#45595d')
B.save(D/'actual-neutral-ring-control-preview.jpg',quality=94)
