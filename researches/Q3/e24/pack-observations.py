"""Pack exact actual captured private training RGB+owner masks; derive conservative visual-only local volume."""
import json,sys,time,hashlib
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,cv2
from PIL import Image
D=Path(__file__).resolve().parent;U=Path(sys.argv[1]);sys.path.insert(0,str(U/'scripts'))
P=D/'fit-input';W=P/'work';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 st=time.monotonic();q=D/'training-original-renders-private';rec=json.load(open(D/'training-capture-receipt-private.json'));assert len(rec['frames'])==192 and all(a['rgb'] and a['owner']for a in rec['matching_prior_qualification'])
 assert rec['stock']['targetTriangles']==580;S=512;scale=rec['stock']['meterPerPixelAtCenter'];dist=rec['stock']['perspectiveDistance'];assert dist==3
 W.mkdir(parents=True);F=np.lib.format.open_memmap(W/'frames.npy','w+',dtype='u1',shape=(192,S,S,3));M=np.lib.format.open_memmap(W/'masks.npy','w+',dtype='u1',shape=(192,S,S))
 for j in range(192):
  k=(j+96)%192;rgb=q/f'{k:03d}-rgb.png';mask=q/f'{k:03d}-owner.png';a=rec['frames'][k]
  assert sha(rgb)==a['actual_rgb_sha'] and sha(mask)==a['actual_mask_sha']
  # Official base.frames uses BGR OpenCV.
  F[j]=np.asarray(Image.open(rgb).convert('RGB'))[:,:,::-1];M[j]=np.asarray(Image.open(mask).convert('RGB')).max(2)>240
  assert M[j].sum()>1000
 F.flush();M.flush()
 a=np.zeros(13);a[0]=1/dist;a[2:4]=(S-1)/2;np.save(W/'cam.npy',a)
 # Only fixed camera and actual observed masks. Coarse voxel support from one source-specific isolated visible silhouette; no native geometry.
 ax=np.arange(-.50+.005,.50,.01);X=np.stack(np.meshgrid(ax,ax,ax,indexing='ij'),-1).reshape(-1,3);FO=dist/scale
 for k in range(0,192,24):
  t=2*np.pi*k/192;fw=np.array([np.sin(t),0,np.cos(t)]);r=np.array([np.cos(t),0,-np.sin(t)]);u=X-dist*fw;z=-(u@fw);x=(FO*(u@r)/z+(S-1)/2).round().astype(int);y=(-FO*u[:,1]/z+(S-1)/2).round().astype(int)
  ma=cv2.dilate(M[k],np.ones((5,5),'u1'));valid=(z>0)&(x>=0)&(x<S)&(y>=0)&(y<S);valid&=ma[np.clip(y,0,S-1),np.clip(x,0,S-1)]>0;X=X[valid];assert len(X)>0
 lo=np.floor((X.min(0)-.030)/.0025)*.0025;hi=np.ceil((X.max(0)+.030)/.0025)*.0025;dims=np.rint((hi-lo)/.0025).astype(int);n=int(np.prod(dims));assert n<=4_000_000
 cfg=json.load(open(U/'scripts/template.json'))
 cfg['video']={'file':'actual native 192 decoded stock training frames','start':0,'count':192,'front':0,'reverse':False};cfg['size']=[S,S];cfg['mmPerPixel']=1000*scale;cfg['camera']['referenceDistance']=dist;cfg['background']={'difference':20,'extra':None}
 # Hair mask adapter uses exact visible owner, not chroma segmentation; original f.hull foreground on actual RGB.
 cfg['hair'].update({'strict':[],'loose':[],'bottomRow':S,'include':[{'x':[float(lo[0]-.003),float(hi[0]+.003)],'y':[float(lo[1]-.003),float(hi[1]+.003)],'z':[float(lo[2]-.003),float(hi[2]+.003)]}],'exclude':[]})
 cfg['volume']={'min':lo.tolist(),'max':hi.tolist()};cfg['head'].update({'centerX':0.,'centerYZ':[.15,0.],'bottomRow':220,'rootAbove':.24,'symmetric':False});cfg['outline']={'back':[0,191]};save(P/'config.json',cfg)
 guide=json.load(open(D/'guide-qualification-private.json'));fmt=lambda a:' '.join(','.join(str(v)for v in p)for p in a)
 reading={'sheets':{'tail':{'frame':guide['packed_guide_j'],'a':fmt(guide['rail_a']),'b':fmt(guide['rail_b']),'sink':0,'tip':[guide['packed_tip_j'],fmt([guide['tip_observed']])]}},'scalp':{'type':'none'}}
 save(P/'reading.json',reading)
 out={'true_192_train_render_receipt_sha':sha(D/'training-capture-receipt-private.json'),'same_prior_qualification_pixels':len(rec['matching_prior_qualification']),'actual_frame_shape':list(F.shape),'actual_visible_mask_shape':list(M.shape),'actual_frame_sha':sha(W/'frames.npy'),'actual_mask_sha':sha(W/'masks.npy'),'known_camera_sha':sha(W/'cam.npy'),'guide_observation_sha':sha(D/'guide-qualification-private.json'),'known_camera_config_sha':sha(P/'config.json'),'reading_sha':sha(P/'reading.json'),'coarse_observed_hull_centres':len(X),'dense_grid_dims':dims.tolist(),'dense_grid_voxels':n,'seconds':time.monotonic()-st,'held_frames_acquired':False}
 save(D/'pack-receipt-private.json',out);print(out,flush=True)
if __name__=='__main__':main()
