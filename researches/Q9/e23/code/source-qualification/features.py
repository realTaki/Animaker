from pathlib import Path
import os
import sys,json,time
import numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from posed_glb import PosedGLB;from render_views import Camera,raster,clay
D=Path(__file__).resolve().parent;source=Path(os.environ['ANIMAKE_AKANE_VRM']).resolve();m=PosedGLB(source);d=np.load(D/'private-native-hair.npz');a=np.load(D/'private-anchor-masks.npz');P=d['P'];F=d['F'];label=d['physical_label'];lab=d['raw_label'];U=d['U'];N=d['N'];W=d['denseW'];M=d['morphP'];ctr=(P.max(0)+P.min(0))*.5;span=float(max(np.ptp(P,axis=0))*1.15);S=640
# true full source context, same head-relative camera. Hair face ordinals retained; others only occlude physical appearance.
PP=[P];FF=[F];n=len(P)
for p in m.parts():
 if p.name=='Body/1':continue
 uu,rv=np.unique(p.triangles,return_inverse=True);PP.append(p.points[uu]);FF.append(rv.reshape(-1,3)+n);n+=len(uu)
PP=np.vstack(PP);FF=np.vstack(FF);out=np.zeros(len(F),int);lay=out.copy();rows=[]
board=Image.new('RGB',(4*300,2*320+75),(246,242,236));g=ImageDraw.Draw(board);ft=lambda x:ImageFont.load_default(size=x);g.text((8,6),'Actual CC0 Akane | original hair salience observation',font=ft(22),fill='#23394a');g.text((8,37),'Actual visible owner contours: outer cyan · inter-piece coral (training/source allocation only)',font=ft(15),fill='#23394a')
t0=time.monotonic()
for j,yaw in enumerate([0,45,90,135,180,225,270,315]):
 c=Camera(ctr,span,yaw,0,size=(S,S));h,_,_=raster(c(PP),FF,c.size,False);good=(h>=0)&(h<len(F));owner=np.zeros(h.shape,int);owner[good]=label[h[good]];outer=np.zeros_like(good);layers=np.zeros_like(good)
 for ax in [0,1]:
  for shift in [-1,1]:
   x=np.roll(owner,shift,axis=ax)
   if ax==0:x[0 if shift==1 else -1]=0
   else:x[:,0 if shift==1 else -1]=0
   outer|=good&(x==0);layers|=good&(x>0)&(x!=owner)
 out[np.unique(h[outer])]+=1;lay[np.unique(h[layers])]+=1
 im=clay(PP,FF,h,c);im[outer]=[39,186,213];im[layers&~outer]=[215,99,95];tile=Image.fromarray(im).resize((285,285));board.paste(tile,((j%4)*300+8,(j//4)*320+69));g.text(((j%4)*300+8,(j//4)*320+55),f'{yaw}° native actual',font=ft(14),fill='#23394a')
 rows.append({'yaw':yaw,'actual_visible_hair_px':int(good.sum()),'outer_edge_px':int(outer.sum()),'visible_layer_edge_px':int(layers.sum()),'outer_face_count':len(np.unique(h[outer])),'layer_face_count':len(np.unique(h[layers]))})
# interpret source physical geometry across exact raw-position weld (native duplicates identical skin weights, rest gauge).
orig=d['original_P'];v,idx,rev=np.unique(orig,axis=0,return_index=True,return_inverse=True);w=P[idx];G=rev[F];es=np.stack([G[:,[0,1]],G[:,[1,2]],G[:,[2,0]]],1).reshape(-1,2);eid=np.repeat(np.arange(len(F)),3);E,inv,count=np.unique(np.sort(es,axis=1),axis=0,return_inverse=True,return_counts=True);o=np.argsort(inv,kind='stable');fp=eid[o];q=inv[o];pair=np.c_[fp[:-1],fp[1:]][q[:-1]==q[1:]];edges=q[:-1][q[:-1]==q[1:]];tri=w[G];norm=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-30);turn=np.degrees(np.arccos(np.clip(np.sum(norm[pair[:,0]]*norm[pair[:,1]],axis=1),-1,1)));curv=np.zeros(len(w));np.maximum.at(curv,E[edges].ravel(),np.repeat(turn,2));curv=curv[rev]
outer=np.zeros(len(P));layer=np.zeros(len(P));np.maximum.at(outer,F.ravel(),np.repeat(out/8,3));np.maximum.at(layer,F.ravel(),np.repeat(lay/8,3))
ed=d['edge'];wd=np.abs(W[ed[:,0]]-W[ed[:,1]]).sum(1);skin=np.zeros(len(P));np.maximum.at(skin,ed.ravel(),np.repeat(wd,2))
root=a['roots'];tip=a['tips'];root_faces=root[F].any(1)
# actual source UV zero-area triangles are immutable under both: preserve source mapping contract.
uv=U[F];area=np.cross(np.c_[uv[:,1]-uv[:,0],np.zeros(len(F))],np.c_[uv[:,2]-uv[:,0],np.zeros(len(F))])[:,2];u0=abs(area)<1e-12;protected=root_faces|u0;lock=d['raw_lock'].copy();lock[F[protected].ravel()]=True
sal=3*outer+2*layer+2*np.clip((curv-10)/50,0,1)+3*tip.astype(float)+2*np.clip(skin/.2,0,1)
# same hard source raw seam and actual attribute variation bounds (both A/B)
base=d['initial_eligible'];dot=np.einsum('ij,ij->i',N[ed[:,0]],N[ed[:,1]])/(np.linalg.norm(N[ed[:,0]],axis=1)*np.linalg.norm(N[ed[:,1]],axis=1)+1e-30);attr=(np.max(abs(U[ed[:,0]]-U[ed[:,1]]),axis=1)<=.12)&(dot>=.5);eligible=base&attr&~lock[ed[:,0]]&~lock[ed[:,1]]
r=[]
for i in np.unique(lab):
 u=np.where(lab==i)[0];r.append({'mass':int(i),'source_T':int((label==i).sum()),'common_hard_lock_raw_V':int(lock[u].sum()),'common_eligible_initial_edges':int((eligible&(lab[ed[:,0]]==i)).sum()),'mean_source_salience':float(sal[u].mean()),'source_outer_feature_raw_V':int((outer[u]>0).sum()),'source_layer_feature_raw_V':int((layer[u]>0).sum()),'source_tip_proxy_raw_V':int(tip[u].sum())})
np.savez_compressed(D/'private-features.npz',lock=lock,protected_faces=protected,salience=sal,outer=outer,layer=layer,curvature=curv,skin_gradient=skin,root=root,tip=tip,outer_face_view_count=out,layer_face_view_count=lay)
board.save(D/'private-source-salience.jpg',quality=91);res={'camera':{'center_m':ctr.tolist(),'span_m':span,'size':S},'native_source_views':rows,'common_root_protected_faces':int(root_faces.sum()),'source_UV_zero_area_protected_faces':int(u0.sum()),'common_hard_locked_vertices':int(lock.sum()),'common_initial_eligible_edges':int(eligible.sum()),'native_source_salience':'B drop score3*outer view fraction+2*layer view fraction+2*clipped native dihedral+3*qualified root-relative distal proxy+2*clipped native weight gradient; exact original source, no held views. Both A/B same hard guards. Distal proxy only one qualified fused mass.','per_mass':r,'source_obs_wall_seconds':time.monotonic()-t0};(D/'feature-qualification.json').write_text(json.dumps(res,indent=2));print('common lock',lock.sum(),'rootfaces',root_faces.sum(),'UV0',u0.sum(),'eligible',eligible.sum(),'obs time',res['source_obs_wall_seconds']);print([(v['mass'],v['common_eligible_initial_edges'])for v in r])
