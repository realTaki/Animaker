import numpy as np,json
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy import sparse
from scipy.sparse.linalg import lsqr
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from base.fit.rest_paint import fit_field
ap=argparse.ArgumentParser();ap.add_argument('poses',type=Path);ap.add_argument('registration',type=Path);ap.add_argument('video_frames',type=Path);ap.add_argument('rest_position_pass',type=Path);ap.add_argument('out',type=Path);args=ap.parse_args()
frames=[f for f in json.load(open(args.poses))['frames'] if f['selected'] and f['role']=='train'];reg=json.load(open(args.registration))['joint_registration'];c0,cx,cz=reg['coefficients'];dy=reg['y_model_to_source_in_head_heights']
def registered(im,ang,source):
 m=505 if source else 369;dx=0 if source else c0+cx*np.cos(np.radians(ang))+cz*np.sin(np.radians(ang));d=0 if source else dy;w,h=216,245;k=m/200
 return np.array(im.convert('RGB').transform((w,h),Image.Transform.AFFINE,(k,0,im.width/2-m*dx-w*k/2,0,k,im.height/2+m*((178-640)/505-d)-9*k),Image.Resampling.NEAREST))
xs=[];ys=[];ids=[]
for f in frames:
 i=f['frame'];a=f['yaw'];src=registered(Image.open(args.video_frames/f'{i:03d}.png'),a,True).astype(float);pos=registered(Image.open(args.rest_position_pass/f'{i:03d}.png'),a,False)
 R,G,B=src.transpose(2,0,1);X=pos/255*np.array([.24,.32,.30])+np.array([-.12,1.36,-.15]);x,y,z=X.transpose(2,0,1);hud=(y>1.405)&(y<1.545)&(z<.064)&(np.abs(x)<.089);m=binary_erosion(np.all(pos>0,axis=-1),iterations=2)&hud
 posi=binary_erosion((R>164)&(R-G>15)&(G<192)&(G>B*.98),iterations=1)
 nega=binary_erosion((R>215)&(G>197)&(R-G>8)&(G>B*.99),iterations=1);sel=m&(posi|nega)
 xyz=X[sel];xyz[:,0]=abs(xyz[:,0]);y=posi[sel];ii=np.random.default_rng(i).choice(len(xyz),min(1800,len(xyz)),False);xs.extend(xyz[ii]);ys.extend(y[ii]);ids.extend([i]*len(ii))
X=np.asarray(xs);Y=np.asarray(ys,dtype=float);idx=np.asarray(ids);s0=np.array([0.,1.405,-.135]);s1=np.array([.09,1.545,.072]);N=np.array([5,9,8]);R,p=fit_field(X,Y*2-1,[s0,s1],N)
print('frames',len(frames),'pixels',len(X),'class fraction',Y.mean(),'threshold',((p>0)==Y).mean(),'shaded sensitivity',np.mean(p[Y>0]>0),'lit specificity',np.mean(p[Y==0]<=0))
args.out.write_text(json.dumps({'profile':'pilot bare-video lighting study; one scalar rest-space field shared across head and the visible neck. No view index.','bounds':[s0.tolist(),s1.tolist()],'shape':N.tolist(),'coefficients':R.round(5).tolist()},separators=(',',':'))+'\n')
