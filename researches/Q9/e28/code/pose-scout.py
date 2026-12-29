"""Source-only actual shared boundary continuity and side-specific support check, no resampled candidates."""
import sys,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
qa=Path(__import__('os').environ['ANIMAKE_QA']);sys.path.insert(0,str(qa));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
D=np.load(__import__('os').environ['ANIMAKE_NATIVE_HAIR_NPZ']);P=D['P'];F=D['F'];L=D['physical_label'];W=D['denseW'];U=D['U'];V,idx,rev=np.unique(D['original_P'],axis=0,return_index=True,return_inverse=True)
q=json.load(open('private-seam-inventory.json'));src=Path(__import__('os').environ['ANIMAKE_AKANE_VRM']);assert hashlib.sha256(src.read_bytes()).hexdigest()=='68e1b0b1393af9010762dcea2aaa037a92cc4bb6e1c501b8929e45aa99db4409';m=PosedGLB(src)
es=np.sort(np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2),axis=1);re,ri,rc=np.unique(es,axis=0,return_inverse=True,return_counts=True);faces=np.repeat(np.arange(len(F)),3);rawlookup={tuple(e):int(faces[np.flatnonzero(ri==i)[0]])for i,e in enumerate(re)if rc[i]==1};d=defaultdict(list)
for a in re[rc==1]:
 u,v=rev[a];key=tuple(sorted((int(u),int(v))));d[key].append(a)
def zrot(a):
 a=np.deg2rad(a);return np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
srcraw=D['source_raw_index'];poses={'rest':P}
for a in [8,-8]:
 p=next(z for z in m.parts(turn={'back_.L.002':zrot(a)})if z.name=='Body/1');poses[f'joint002-{a:+d}']=p.points[srcraw]
NF=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]]);NF/=np.maximum(np.linalg.norm(NF,axis=1,keepdims=True),1e-30)
out=[];private={};bo=Image.new('RGB',(3*340,2*365+52),(243,240,235));dr=ImageDraw.Draw(bo);ft=lambda n:ImageFont.load_default(size=n);dr.text((10,8),'Actual Akane source seam stations and genuine native diagnostic joint poses',font=ft(22),fill='#243847')
for row,id0 in enumerate([33,61]):
 rr=next(x for x in q['paths']if x['ID']==id0);ph=rr['private_indices'];pairs=[];ok=True;seq=[[],[]];sf=[[],[]]
 for i,(u,v)in enumerate(zip(ph[:-1],ph[1:])):
  aa=d[tuple(sorted((u,v)))];aa=[e if rev[e[0]]==u else e[::-1]for e in aa]
  if len(aa)!=2:ok=False;break
  if i==0:aa=sorted(aa,key=lambda a:tuple(a))
  else:
   r=[0,1]if aa[0][0]==seq[0][-1]and aa[1][0]==seq[1][-1]else ([1,0]if aa[1][0]==seq[0][-1]and aa[0][0]==seq[1][-1]else None)
   if r is None:ok=False;break
   aa=[aa[k]for k in r]
  for s,e in enumerate(aa):
   if i==0:seq[s].append(int(e[0]))
   seq[s].append(int(e[1]));sf[s].append(rawlookup[tuple(sorted(e))])
 if not ok:out.append({'id':id0,'side_raw_chain_consistent':False});continue
 a,b=map(np.asarray,seq);assert np.array_equal(P[a],P[b]) and np.array_equal(W[a],W[b])
 def angles(f):return np.degrees(np.arccos(np.clip((NF[f[:-1]]*NF[f[1:]]).sum(1),-1,1)))
 al,ar=angles(sf[0]),angles(sf[1]);uv1,uv2=U[a],U[b]
 p0=P[a];support=[]
 for j,(key,p)in enumerate(poses.items()):
  w0=p[a];w1=p[b];gap=np.linalg.norm(w0-w1,axis=1)*1000;move=np.linalg.norm(w0-p0,axis=1)*1000;length=np.linalg.norm(np.diff(w0,axis=0),axis=1).sum()*1000;support.append({'pose':key,'actual_native_pair_max_gap_mm':float(gap.max()),'native_pose_displacement_max_mm':float(move.max()),'actual_seam_length_mm':float(length)})
  k=rr['native_masses'][0];f=F[L==k];u=np.unique(f);x=p[u];c=(x.max(0)+x.min(0))/2;span=float(np.ptp(x,axis=0).max()*1.18);cam=Camera(c,span,45,0,size=(340,340));h,_b,_=raster(cam(p),f,cam.size,False);im=Image.fromarray(clay(p,f,h,cam));g=ImageDraw.Draw(im);xy=cam(w0)
  for i,z in enumerate(xy):
   g.ellipse((z[0]-2,z[1]-2,z[0]+2,z[1]+2),fill='#23cada')
  bo.paste(im,(340*j,52+365*row+25));dr.text((340*j+8,52+365*row+5),f'Actual path{id0} | {key}',font=ft(14),fill='#243847')
 private[f'id{id0}a']=a;private[f'id{id0}b']=b
 out.append({'id':id0,'side_raw_chain_consistent':True,'native_mass':rr['native_masses'][0],'matched_native_stations':len(a),'native_positions_and_weights_exact':True,'adjacent_source_faces_per_side':[len(set(f))for f in sf],'mean_native_face_turn_deg_sides':[float(al.mean()),float(ar.mean())],'side_face_turn_abs_diff_mean_deg':float(np.abs(al-ar).mean()),'side_face_turn_diff_gt5deg_count':int((np.abs(al-ar)>5).sum()),'actual_UV_distortion_side_differ':bool(not np.array_equal(uv1,uv2)),'actual_pose_checks':support})
 (Path('private-seam-chains.npz')).write_bytes(b'') if False else None
np.savez_compressed('private-seam-chains.npz',**private);bo.save('private-native-seam-pose-board.jpg',quality=90);Path('pose-scout.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
