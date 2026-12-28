"""Actual source GLB geometry + texture CPU raster, fixed original camera.
Held RGB observations and evaluation-only source optic IDs/controls separate."""
from native_glb import *
import argparse,ctypes as C,time,resource
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text())
class Camera:
 def __init__(self,g,cfg):
  t=g.pose(0,0,0,{cfg['face_node'],*cfg['optics'].values()});p=t[cfg['face_node']]['P'];lo=p.min(0);hi=p.max(0);H=hi[1]-lo[1]
  self.S=cfg['input_px'];self.scale=self.S*cfg['camera']['face_height_fraction']/H;self.center=np.array([(lo[0]+hi[0])/2,lo[1]+H*cfg['camera']['center_face_y_fraction'],0])
  self.eye={side:t[i]['P'] for side,i in cfg['optics'].items()}
 def xy(self,p):
  return (p[:,:2]-self.center[:2])*[self.scale,-self.scale]+self.S/2
 def box(self,side,yaw,pad):
  p=self.eye[side]@Rotation.from_euler('y',yaw,degrees=True).as_matrix().T;q=self.xy(p);mn=np.maximum(0,np.floor(q.min(0)-pad).astype(int));mx=np.minimum(self.S,np.ceil(q.max(0)+pad).astype(int));return [int(mn[0]),int(mn[1]),int(mx[0]),int(mx[1])]
 def to_json(self):
  return {'center_m':self.center.tolist(),'pixels_per_m':self.scale,'resolution':self.S,'eye_centroids_m':{s:p.mean(0).tolist()for s,p in self.eye.items()},'fixed_native_head_orientation':True}
class Renderer:
 def __init__(self,g,cfg):
  self.g=g;self.cfg=cfg;self.cam=Camera(g,cfg);self.lib=C.CDLL(str(ROOT/'raster.so'));D=np.ctypeslib.ndpointer
  self.lib.render.argtypes=[C.c_int,C.c_int,D(np.float32),D(np.float32),D(np.float32),D(np.float32),D(np.int32),D(np.int32),D(np.int32),D(np.float32),D(np.int32),D(np.float32),D(np.uint8),D(np.int32)]
  self.lib.render.restype=None;tex=[];spec=[];off=0
  for im in g.im:
   z=im.astype(np.float32)/255.;z=np.where(z<=.04045,z/12.92,((z+.055)/1.055)**2.4);H,W=im.shape[:2];spec.append([off,W,H]);off+=z.size;tex.append(z.ravel())
  self.tex=np.ascontiguousarray(np.concatenate(tex),np.float32);self.spec=np.ascontiguousarray(spec,np.int32)
  self.mat={i:g.material(i)for i in g.parts}
 def run(self,L,R,yaw):
  allp=[];allc=[];alln=[];allu=[];tag=[];tex=[];unlit=[];S=self.cam.S
  P=self.g.pose(L,R,yaw)
  for i,m in P.items():
   v=m['P'];F=m['F'];p=np.c_[self.cam.xy(v),v[:,2]].astype(np.float32);tri=p[F]
   lo=tri[:,:,:2].min(1);hi=tri[:,:,:2].max(1);sel=((lo<S).all(1)&(hi>=0).all(1))
   if not sel.any():continue
   F=F[sel];C,UV,tid,U=self.mat[i];allp.append(tri[sel]);allc.append(C[F]);alln.append(m['N'][F]);allu.append(UV[F]);tag.append(np.full(len(F),i+1,np.int32));tex.append(np.full(len(F),tid,np.int32));unlit.append(np.full(len(F),U,np.int32))
  ff=lambda x:np.ascontiguousarray(np.concatenate(x),np.float32);ii=lambda x:np.ascontiguousarray(np.concatenate(x),np.int32)
  rgb=np.zeros((S,S,3),np.uint8)+np.array(self.cfg['camera']['background_rgb'],np.uint8);depth=np.full((S,S),-np.inf,np.float32);id=np.zeros((S,S),np.int32)
  x=ff(allp);self.lib.render(len(x),S,x,ff(allc),ff(alln),ff(allu),ii(tag),ii(tex),ii(unlit),self.tex,self.spec,depth,rgb,id)
  return rgb,id
def save_img(p,rgb):Image.fromarray(rgb).save(p,compress_level=4);return SHA(p)
def roster(cfg):
 rows=[];s=0
 for yaw in cfg['yaw_deg']:
  for e in cfg['events']:
   for t,v in enumerate(cfg['stages']):
    rows.append({'id':f'v{len(rows):03d}','sequence':f's{s:02d}','frame':t,'yaw':yaw,'L':v if e in ['L','B']else 0,'R':v if e in ['R','B']else 0,'event':e,'kind':'front-diagnostic'if yaw==0 else 'held-oblique'})
   s+=1
 for t,yaw in enumerate(cfg['neutral_turn_yaw']):rows.append({'id':f'v{len(rows):03d}','sequence':f's{s:02d}','frame':t,'yaw':yaw,'L':0,'R':0,'event':'neutral','kind':'held-neutral-turn'})
 return rows
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--asset',required=True,type=Path);ap.add_argument('--stage',required=True,choices=['calibration','held']);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--calibration-freeze',type=Path);a=ap.parse_args()
 assert SHA(a.asset)==CFG['source_sha256'];t=time.monotonic();a.out.mkdir(exist_ok=False)
 g=GLB(a.asset);r=Renderer(g,CFG);camera=r.cam.to_json()
 if a.stage=='calibration':
  rows=[]
  for label,L,R in [('neutral',0,0),('Lclosed',1,0),('Rclosed',0,1)]:
   rgb,id=r.run(L,R,0);f=label+'.png';h=save_img(a.out/f,rgb);q=label+'-id.npz';np.savez_compressed(a.out/q,id=id)
   rows.append({'label':label,'L':L,'R':R,'image':f,'image_sha256':h,'id_file':q,'id_sha256':SHA(a.out/q)})
  d={'source_sha256':SHA(a.asset),'camera':camera,'rows':rows,'seconds':time.monotonic()-t};(a.out/'receipt.json').write_text(json.dumps(d,indent=2)+'\n')
 else:
  assert a.calibration_freeze and a.calibration_freeze.exists();cal=json.loads(a.calibration_freeze.read_text());assert cal['camera']==camera and cal['source_sha256']==SHA(a.asset)
  obs=a.out/'observations';truth=a.out/'eval-only';obs.mkdir();truth.mkdir();O=[];E=[]
  for o in roster(CFG):
   rgb,id=r.run(o['L'],o['R'],o['yaw']);p=o['id']+'.png';h=save_img(obs/p,rgb);z=o['id']+'-id.npz';np.savez_compressed(truth/z,id=id)
   # No event labels or true closure in the observation receipt.
   O.append({**{k:o[k]for k in ['id','sequence','frame','yaw']},'image':p,'image_sha256':h,'roi':{side:r.cam.box(side,o['yaw'],CFG['baseline']['roi_pad_px'])for side in ['L','R']}})
   E.append({**o,'id_file':z,'id_sha256':SHA(truth/z),'source_rgb_sha256':h})
  (obs/'receipt.json').write_text(json.dumps({'source_sha256':SHA(a.asset),'camera':camera,'calibration_freeze_sha256':SHA(a.calibration_freeze),'rows':O},indent=2)+'\n')
  (truth/'receipt.json').write_text(json.dumps({'source_sha256':SHA(a.asset),'observation_receipt_sha256':SHA(obs/'receipt.json'),'rows':E,'seconds':time.monotonic()-t},indent=2)+'\n')
 print(a.stage,'actual source render seconds',time.monotonic()-t)
if __name__=='__main__':main()
