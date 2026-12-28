import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scratch.pilot.adapters.fit.rest_paint import fit_field
ap=argparse.ArgumentParser();ap.add_argument('poses',type=Path);ap.add_argument('registration',type=Path);ap.add_argument('video_frames',type=Path);ap.add_argument('rest_position_pass',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args()
frames=[f for f in json.load(open(args.poses))['frames'] if f['selected'] and f['role']=='train'];reg=json.load(open(args.registration))['joint_registration'];c0,cx,cz=reg['coefficients'];dy=reg['y_model_to_source_in_head_heights']
def registered(im,ang,source):
 m=505 if source else 369;dx=0 if source else c0+cx*np.cos(np.radians(ang))+cz*np.sin(np.radians(ang));d=0 if source else dy;w,h=216,245;k=m/200
 return np.array(im.convert('RGB').transform((w,h),Image.Transform.AFFINE,(k,0,im.width/2-m*dx-w*k/2,0,k,im.height/2+m*((178-640)/505-d)-9*k),Image.Resampling.NEAREST))
frames=sorted(frames,key=lambda f:f['yaw'])
data=[]
for fi,f in enumerate(frames):
 i=f['frame'];a=f['yaw'];src=registered(Image.open(args.video_frames/f'{i:03d}.png'),a,True).astype(float);pos=registered(Image.open(args.rest_position_pass/f'{i:03d}.png'),a,False)
 R,G,B=src.transpose(2,0,1);X=pos/255*np.array([.24,.32,.30])+np.array([-.12,1.36,-.15]);x,y,z=X.transpose(2,0,1)
 # Head/neck only. Keep ears, ink, border, clothes and background out of the source labels.
 m=binary_erosion(np.all(pos>0,axis=-1),iterations=2)&(y>1.405)&(y<1.54)&(z<.045)&(np.abs(x)<.086)
 occ=(np.abs(x)>.052)&(y>1.476)&(z>-.04)
 light=(R>225)&(G>=198)&(R-G>8)&(G-B>-1);dark=(R>162)&(R<226)&(R-G>19)&(G<192)&(G-B>-3)
 valid=m&~occ&(light|dark)
 if not np.any(valid):continue
 sd=distance_transform_edt(~light)-distance_transform_edt(~dark)
 sd=np.clip(sd/8,-2.5,2.5);sel=np.flatnonzero(valid);sel=np.random.default_rng(i).choice(sel,min(2600,len(sel)),False)
 arr=X.reshape(-1,3)[sel];arr[:,0]=abs(arr[:,0]);data.append((f,fi,arr,sd.ravel()[sel]))
x=np.concatenate([u[2] for u in data]);tar=np.concatenate([u[3] for u in data]);ids=np.concatenate([np.repeat(u[1],len(u[2])) for u in data]);lo=np.array([0,1.405,-.135]);hi=np.array([.09,1.545,.072])
# Fixed regularization selected within the training poses, never from the
# sealed views. All poses use the same vertex field and rigid registration.
N=(7,11,9);weights=np.ones(len(x))
for j in np.unique(ids):weights[ids==j]=1500/np.sum(ids==j)
coeff,pred=fit_field(x,tar,[lo,hi],N,.7,.23,weights)
print('training poses',len(data),'samples',len(tar),'sign agreement',np.mean((pred>0)==(tar>0)))
args.out.write_text(json.dumps({'profile':'Pilot bare video: 32 training poses, single rest-space light-boundary field. Hair, ears and source outlines are excluded. No per-camera correction.','bounds':[lo.tolist(),hi.tolist()],'shape':list(N),'coefficients':coeff.round(5).tolist()},separators=(',',':'))+'\n')
