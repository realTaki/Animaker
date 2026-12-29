from pathlib import Path
import os
import sys,json
import numpy as np
from scipy.ndimage import distance_transform_edt,label,binary_fill_holes
from PIL import Image,ImageDraw,ImageFont
R=Path(os.environ['ANIMAKE_REPO']).resolve();sys.path.insert(0,str(R/'base/qa'));from render_views import Camera,raster,clay;from strict_crossing_gate import exact,cross_exact
O=Path(os.environ['ANIMAKE_CARLOTTA_PRIVATE_RUN']).resolve();d=np.load(O/'private-native.npz');P=d['p19_2'];F=d['f19_2'];C=(P.min(0)+P.max(0))/2;span=float(max(np.ptp(P,axis=0))*1.42);S=512
# Source actual independent physical closed top ahoge; only two source training views.
E=np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2);E,n=np.unique(np.unique(np.sort(E,axis=1),axis=0,return_inverse=True)[0],axis=0,return_counts=True)
# Actual source native top hair context from original source; shared isolation known source group, not automatic extraction.
ctx={f'h{i}':(d[f'p19_{i}'],d[f'f19_{i}'])for i in range(1,9)if i!=2};ctx.update({'back':(d['p20'],d['f20']),'head':(d['p25'],d['f25']),'hairpin':(d['p7'],d['f7']),'headbow':(d['p8'],d['f8'])})
maskraw={};rows=[];font=lambda n:ImageFont.load_default(size=n);board=Image.new('RGB',(3*360,2*370+85),(246,243,238));g=ImageDraw.Draw(board);g.text((8,6),'PRIVATE actual Carlotta top curled hair | source-only two-axis qualification',font=font(22),fill='#233748');g.text((8,40),'Whole source context / actual isolated hair shape / actual binary source mask (known isolate)',font=font(14),fill='#233748')
for j,yaw in enumerate([180,90]):
 c=Camera(C,span,yaw,0,size=(S,S));h,_,de=raster(c(P),F,c.size,False);iso=h>=0;im=clay(P,F,h,c);u=[];f=[];off=0
 for p,x in ctx.values():u.append(p);f.append(x+off);off+=len(p)
 u=np.vstack(u);f=np.vstack(f);hc,_,dc=raster(c(u),f,c.size,False);yy=h>=0;vis=yy&(de>dc);b=clay(u,f,hc,c);b[vis]=im[vis];b[vis]=(b[vis]*.35+np.array([98,181,202])*.65).astype('u1')
 n=label(iso)[1];holes=int(label(binary_fill_holes(iso)&~iso)[1]);rr=np.flatnonzero(iso.any(1));multi=sum(np.sum(np.diff(np.flatnonzero(iso[y]))>1)>0 for y in rr);cc=int(vis.sum());rows.append({'yaw':yaw,'actual_isolated_pixels':int(iso.sum()),'connected_islands':n,'holes':holes,'multi_run_Y_rows':int(multi),'valid_Y_rows':len(rr),'actual_context_visible_fraction':cc/iso.sum()});maskraw[f'iso_{yaw}']=iso;maskraw[f'vis_{yaw}']=vis
 for i,z in enumerate([b,im,np.repeat((iso*55+~iso*248)[...,None],3,axis=2).astype('u1')]):board.paste(Image.fromarray(z).resize((342,342)),(i*360+8,j*370+77))
 g.text((8,j*370+60),f'Yaw {yaw}°',font=font(13),fill='#233748')
board.save('private-source-qualification.jpg',quality=92);np.savez_compressed('private-observation.npz',**maskraw)
ed=np.stack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]],axis=1).reshape(-1,2);ed,count=np.unique(np.sort(ed,axis=1),axis=0,return_counts=True)
res={'source_sha256':'cfe44a45f37cbd96566819e8d950da501fbcaf60145893d743b4bc34964acf76','source_scope':'Actual Carlotta native independent material19 h2 crown ahoge; private reference, no source/candidate images/geometry published. Source non-commercial licensing known. Not complete braid/whole hair.','source_native_T':len(F),'source_V':len(P),'boundary_edges':int((count==1).sum()),'nonmanifold_edges':int((count>2).sum()),'Euler':len(P)-len(ed)+len(F),'source_strict_self_pairs':len(exact(P,F,np.ones(len(F),bool))),'source_cam':{'center_m':C.tolist(),'span_m':span,'S':S},'source_train':rows}
(Path('qualification.json')).write_text(json.dumps(res,indent=2));print(res)
